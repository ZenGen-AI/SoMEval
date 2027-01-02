"""Regression tests for feedback and filter pipeline audit fixes (P0-11..P0-13, R-1..R-3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from feedback.prompts import build_batch_diagnosis_prompt, build_stage2_generation_from_report_prompt
from feedback.report_summary import generate_summary_report
from feedback.stage1_load_predictions import load_bad_cases_from_predictions
from feedback.stage2_diagnosis import (
    DimensionDiagnosisReport,
    allocate_reports_by_dimension,
    run_stage2_dimension_diagnosis,
)
from feedback.stage3_synthesis import (
    BigToMQuestionFlat,
    EmoBenchQuestionFlat,
    FanToMQuestionFlat,
    HiToMQuestionFlat,
    SoMBenchQ3Flat,
    SocialIQASynthesisOutput,
    ToMBenchQuestionFlat,
    run_stage3_synthesis,
)
from feedback.stage4_lsh_filter import run_stage4_lsh_filter
from filter.eval.eval_passk import _BUCKET_API_ERROR, run_passk_on_df
from filter.eval.eval_shortcut import run_shortcut_on_df
from filter.pipeline import assign_labels, run_finalize, run_single_iteration
from src.evaluation.storage import save_metrics, write_prediction_file
from src.llm.client import LLMResponse


def test_p0_11_feedback_stage1_joins_by_sample_id_and_per_repeat_gold(tmp_path):
    # Model A and Model B have DIFFERENT sample_index orders for the same sample_ids,
    # and repeat 0 vs repeat 1 have DIFFERENT shuffled correct_letters!
    exp_a = tmp_path / "results" / "ToMBench" / "modelA" / "exp_001"
    exp_b = tmp_path / "results" / "ToMBench" / "modelB" / "exp_001"
    exp_a.mkdir(parents=True)
    exp_b.mkdir(parents=True)

    rec_a = [
        {
            "sample_id": "sid-alpha", "sample_index": 0, "repeat": 0,
            "story": "Alpha story", "question": "Alpha Q?",
            "correct_answers": ["yes"], "wrong_answers": ["no"],
            "options": {"A": "yes", "B": "no"}, "correct_letters": ["A"],
            "prompt": "P-A-r0", "pred": {"content": r"\boxed{B}", "reasoning": "r"},
            "meta": {"ability": "belief", "lang": "en"}, "prompt_type": "mcq_single",
            "extractor": "cot", "scoring_version": 2,
        },
        {
            "sample_id": "sid-alpha", "sample_index": 0, "repeat": 1,
            "story": "Alpha story", "question": "Alpha Q?",
            "correct_answers": ["yes"], "wrong_answers": ["no"],
            "options": {"A": "no", "B": "yes"}, "correct_letters": ["B"],
            "prompt": "P-A-r1", "pred": {"content": r"\boxed{A}", "reasoning": ""},
            "meta": {"ability": "belief", "lang": "en"}, "prompt_type": "mcq_single",
            "extractor": "cot", "scoring_version": 2,
        },
    ]
    rec_b = [
        {
            "sample_id": "sid-beta", "sample_index": 0, "repeat": 0,
            "story": "Beta story", "question": "Beta Q?",
            "correct_answers": ["cat"], "wrong_answers": ["dog"],
            "options": {"A": "cat", "B": "dog"}, "correct_letters": ["A"],
            "prompt": "P-B-beta", "pred": {"content": r"\boxed{A}", "reasoning": ""},
            "meta": {"ability": "belief", "lang": "en"}, "prompt_type": "mcq_single",
            "extractor": "cot", "scoring_version": 2,
        },
        {
            "sample_id": "sid-alpha", "sample_index": 1, "repeat": 0,
            "story": "Alpha story", "question": "Alpha Q?",
            "correct_answers": ["yes"], "wrong_answers": ["no"],
            "options": {"A": "no", "B": "yes"}, "correct_letters": ["B"],
            "prompt": "P-B-alpha", "pred": None,
            "meta": {"ability": "belief", "lang": "en"}, "prompt_type": "mcq_single",
            "extractor": "cot", "scoring_version": 2,
        },
    ]
    write_prediction_file(exp_a, rec_a)
    write_prediction_file(exp_b, rec_b)
    save_metrics(exp_a, [{"accuracy": 0.0, "per_sample_results": [
        {"sample_id": "sid-alpha", "repeat": 0, "is_correct": False},
        {"sample_id": "sid-alpha", "repeat": 1, "is_correct": False},
    ]}])
    save_metrics(exp_b, [{"accuracy": 0.5, "per_sample_results": [
        {"sample_id": "sid-beta", "repeat": 0, "is_correct": True},
        {"sample_id": "sid-alpha", "repeat": 0, "is_correct": False},
    ]}])

    out_dir = load_bad_cases_from_predictions(
        dataset_name="ToMBench",
        predictions_root=str(tmp_path / "results"),
        models=[{"name": "modelA", "exp": None}, {"name": "modelB", "exp": None}],
        output_dir=str(tmp_path / "bad_cases"),
    )
    rows = [json.loads(line) for line in (out_dir / "bad_cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert all(r["sample_id"] == "sid-alpha" for r in rows)
    assert all(r["_difficulty"] == 3 for r in rows)

    # Repeat 0 had gold=A/wrong=B; Repeat 1 had gold=B/wrong=A (NOT gold=A from repeat 0!)
    by_mr = {(r["_model"], r["_repeat"]): r for r in rows}
    assert by_mr[("modelA", 0)]["_gold_answer"] == "A"
    assert by_mr[("modelA", 0)]["_wrong_answer"] == "B"
    assert by_mr[("modelA", 1)]["_gold_answer"] == "B"
    assert by_mr[("modelA", 1)]["_wrong_answer"] == "A"
    assert by_mr[("modelB", 0)]["_gold_answer"] == "B"


def test_p0_12_feedback_prompts_stage2_and_stage3_schemas(tmp_path, monkeypatch):
    from src import runner

    # Prompt truncation preserves tail question+options
    long_prompt = ("Story sentence. " * 200) + "\nQuestion: Final target?\nA. yes\nB. no"
    diag_prompt = build_batch_diagnosis_prompt(
        [{"_actual_prompt": long_prompt, "_wrong_answer": "B", "_gold_answer": "A"}],
        dimension="belief",
        dataset_name="ToMBench",
    )
    assert "Final target?" in diag_prompt and "B. no" in diag_prompt

    # Empty {} previous_question does not inject bogus retry section; EmoBench/FanToM rules fixed
    gen_emo = build_stage2_generation_from_report_prompt(
        {"dimension": "joy", "primary_cognitive_operation": "emotion_attribution"},
        dataset_name="EmoBench",
        previous_question={},
    )
    assert "RETRY" not in gen_emo
    assert "Meta.choice_texts" not in gen_emo
    gen_fantom = build_stage2_generation_from_report_prompt(
        {"dimension": "infoAccessibilityQA_list", "primary_cognitive_operation": "information_access"},
        dataset_name="FanToM",
    )
    assert "varies Correct_Answer" not in gen_fantom

    # Stage 3 schema fixes: ToMBench Ph.D., stem stripping, meta.ability, reject unparseable
    tb = ToMBenchQuestionFlat(
        story="Dr. Lin spoke.",
        question="What degree? A. Ph.D. in physics B. M.A. C. B.S. D. None",
        correct_letter="A",
        meta_ability="false_belief",
        meta_id="s1",
    ).to_storage_dict()
    assert tb["answer"]["correct_answers"] == ["Ph.D. in physics"]
    assert len(tb["answer"]["wrong_answers"]) == 3
    assert tb["question"] == "What degree?"
    assert tb["meta"]["ability"] == "false_belief"

    with pytest.raises(ValueError, match="Failed to parse"):
        ToMBenchQuestionFlat(
            story="S", question="No options here", correct_letter="A", meta_ability="x", meta_id="s2"
        ).to_storage_dict()

    # SoMBenchQ3Flat: strips trailing punctuation, rejects invalid verdict instead of flipping to "无法确定"
    q3_ok = SoMBenchQ3Flat(story="①故事", question="陈述", correct_verdict="是。", meta_dim="1.1.1").to_storage_dict()
    assert q3_ok["answer"]["correct_answers"] == ["是"]
    with pytest.raises(ValueError, match="非法 verdict"):
        SoMBenchQ3Flat(story="①故事", question="陈述", correct_verdict="可能吧", meta_dim="1.1.1").to_storage_dict()

    # HiToM / EmoBench / BigToM / FanToM required meta fields preserved
    ht = HiToMQuestionFlat(
        story_full="S", question="Q", correct_answer="box",
        **{f"wrong_{i}": f"w{i}" for i in range(1, 15)}, meta_id="h1", meta_order=3,
    ).to_storage_dict()
    assert ht["meta"]["order"] == 3

    em = EmoBenchQuestionFlat(
        story_full="S", question="Q", correct_answer="joy",
        wrong_answer_1="sad", wrong_answer_2="anger",
        meta_id="e1", meta_question_subtype="cause",
        meta_coarse_category="positive", meta_finegrained_category="joy",
        meta_dimension="emotion",
    ).to_storage_dict()
    assert em["meta"]["coarse_category"] == "positive"
    assert em["meta"]["question_subtype"] == "cause"

    bt = BigToMQuestionFlat(
        story_full="S", question="Q", correct_answer="a", wrong_answer="b",
        meta_id="b1", meta_condition_type="false_belief", meta_dimension="first_order",
    ).to_storage_dict()
    assert bt["meta"]["dimension"] == ["false_belief"]

    ft = FanToMQuestionFlat(
        story_full="Full", story_summary="Short", question="Q",
        correct_names=["Alice"], wrong_names=["Bob"],
        meta_id="snip1__infoAccessibilityQA_list__1", meta_question_type="infoAccessibilityQA_list",
    ).to_storage_dict()
    assert ft["meta"]["short_context"] == "Short"
    assert ft["meta"]["snippet_id"] == "snip1"

    # Stage 2: allocate uses dim_weights (error_rate), and generates n_reports even if n_reports > len(dim_cases)
    alloc = allocate_reports_by_dimension({"a": 10, "b": 2}, 4, dim_weights={"a": 0.1, "b": 0.9})
    assert alloc["b"] > alloc["a"]

    s1_dir = tmp_path / "s1"
    s1_dir.mkdir()
    (s1_dir / "bad_cases.jsonl").write_text(
        json.dumps({"sample_idx": 0, "row_data": {"meta": {"ability": "belief", "lang": "en"}}, "_actual_prompt": "P", "_wrong_answer": "B", "_gold_answer": "A"}) + "\n",
        encoding="utf-8",
    )
    (s1_dir / "dim_stats.json").write_text(json.dumps({"belief": {"total": 2, "wrong": 1, "error_rate": 0.5}}), encoding="utf-8")

    seen_modes = []
    class _FakeStage2:
        def batch_generate_structure(self, prompts, schema, **kwargs):
            seen_modes.append(kwargs.get("mode"))
            val = DimensionDiagnosisReport(
                dimension="belief", common_error_patterns=["p"], primary_cognitive_operation="belief_state_update",
                recommended_synthesis_themes=["t"], difficulty_distribution={"hard": 1.0},
            )
            return [LLMResponse(content=val, reasoning="") for _ in prompts]

    monkeypatch.setattr(runner, "create_llm_client", lambda cfg: _FakeStage2())
    rep_dir = run_stage2_dimension_diagnosis(str(s1_dir), "ToMBench", {}, total_reports=3, bad_cases_per_report=1, output_dir=str(tmp_path / "diag"))
    rep_lines = (rep_dir / "dimension_reports.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rep_lines) == 3
    assert seen_modes == ["create"]

    # Stage 3: unregistered dataset uses SocialIQASynthesisOutput + model-scoped IDs + subset resume
    seen_schemas = []
    class _FakeStage3:
        def batch_generate_structure(self, prompts, schema, **kwargs):
            seen_schemas.append(schema)
            from feedback.stage3_synthesis import SocialIQAQuestionFlat
            q = SocialIQAQuestionFlat(
                story_full="S", question="Q", correct_answer="c", wrong_answer_1="w1", wrong_answer_2="w2",
                meta_id="x", meta_dimension="xWant", meta_difficulty="hard",
            )
            return [LLMResponse(content=schema(questions=[q]), reasoning="") for _ in prompts]

    monkeypatch.setattr(runner, "create_llm_client", lambda cfg: _FakeStage3())
    out_file = run_stage3_synthesis(str(rep_dir), "CustomUnknownDS", {}, samples_per_report=1, output_dir=str(tmp_path / "raw"), model_name="org/modelA")
    assert seen_schemas == [SocialIQASynthesisOutput]
    synth_items = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(synth_items) == 3
    assert synth_items[0]["meta"]["id"].startswith("synthetic_customunknownds_org_modelA_")


def test_p0_13_stage4_leakage_guard_and_summary_and_cli(tmp_path):
    # Empty test index refuses to pass candidates silently
    out = tmp_path / "out"
    raw = out / "_intermediate" / "synth_raw" / "ToMBench" / "candidates_m1.jsonl"
    raw.parent.mkdir(parents=True)
    raw.write_text(json.dumps({"story": "S", "question": "Q", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "1"}}) + "\n")
    with pytest.raises(RuntimeError, match="Test leakage index is empty"):
        run_stage4_lsh_filter({"leakage_guard": {"test_root": str(tmp_path / "nonexistent")}}, [{"name": "ToMBench"}], out)

    # Stale parquet removed when 0 rows pass, and summary report lists datasets/<DS>.parquet
    test_dir = tmp_path / "tests" / "ToMBench"
    test_dir.mkdir(parents=True)
    row = {"story": "Exact leaked story for test.", "question": "Q?", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "t1"}}
    pd.DataFrame([row]).to_parquet(test_dir / "test.parquet")
    raw.write_text(json.dumps(row) + "\n", encoding="utf-8")
    stale = out / "datasets" / "ToMBench.parquet"
    stale.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_parquet(stale)

    stats = run_stage4_lsh_filter({"leakage_guard": {"test_root": str(tmp_path / "tests")}}, [{"name": "ToMBench"}], out)
    assert stats["ToMBench"]["synth_clean"] == 0
    assert not stale.exists()

    # Summary report scans datasets/<DS>.parquet
    pd.DataFrame([row]).to_parquet(stale)
    md = generate_summary_report({"ToMBench": {"synth_clean": 1}}, ["ToMBench"], "all", "m", out)
    assert "ToMBench.parquet" in md

    # run_feedback allows stage="dedupe" without synthesis_model
    import run_feedback
    cfg = tmp_path / "fb_dedupe.yaml"
    cfg.write_text(yaml.safe_dump({
        "stage": "dedupe",
        "output_path": str(out),
        "synthesis_datasets": [{"name": "ToMBench"}],
        "leakage_guard": {"test_root": str(tmp_path / "tests")},
    }), encoding="utf-8")
    assert run_feedback.run_pipeline(str(cfg)) == 0


def test_p0_13_filter_api_error_open_shortcut_and_duplicate_id_alignment(tmp_path):
    # 1. All-API-error pass@k -> bucket=api_error, label=api_error (NOT hard!)
    class _FailingClient:
        def batch_generate(self, prompts, desc="", **kwargs):
            return [LLMResponse(content=None, reasoning="") for _ in prompts]

    df = pd.DataFrame([
        {"story": "S0", "question": "Q0?", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "dup"}},
        {"story": "S1", "question": "Q1?", "answer": {"correct_answers": ["c"], "wrong_answers": ["d"]}, "meta": {"id": "dup"}},
    ])
    pk = run_passk_on_df(df, "ToMBench", k=3, simple_client=_FailingClient())
    assert list(pk["bucket"]) == [_BUCKET_API_ERROR, _BUCKET_API_ERROR]

    # 2. Open question skips no_options shortcut probe (never falsely labeled shortcut)
    class _WrongOpenClient:
        def __init__(self):
            self.calls = 0

        def batch_generate(self, prompts, desc="", **kwargs):
            self.calls += len(prompts)
            return [LLMResponse(content="completely wrong", reasoning="") for _ in prompts]

    open_df = pd.DataFrame([
        {"story": "Open story", "question": "Open Q?", "answer": {"correct_answers": ["blue"], "wrong_answers": []}, "meta": {"id": "open-1"}},
    ])
    wrong_cli = _WrongOpenClient()
    sc = run_shortcut_on_df(open_df, "ToMBench", k=3, simple_client=wrong_cli, judge_client=wrong_cli)
    assert wrong_cli.calls == 0
    assert bool(sc.iloc[0]["is_shortcut"]) is False

    # 3. Duplicate meta.id rows align cleanly across Phase B/C/D and preserve both distinct rows in finalize
    class _DupTestClient:
        def batch_generate(self, prompts, desc="", **kwargs):
            out = []
            for p in prompts:
                if desc.startswith("answerability"):
                    # Row 1 (story S1) is answerable, Row 2 (story S2) is unanswerable
                    lbl = "answerable" if "Story S1" in p else "missing_info"
                    out.append(LLMResponse(content=json.dumps({"label": lbl, "reason": "r"}), reasoning=""))
                else:
                    # Row 0 (Story S0): always passes -> easy; Row 1 (S1) & Row 2 (S2): always fail -> all_failed
                    if "Story S0" in p:
                        # Pick letter matching 'right0'
                        letter = "A" if "A. right0" in p else "B"
                        out.append(LLMResponse(content=f"\\boxed{{{letter}}}", reasoning=""))
                    else:
                        out.append(LLMResponse(content=r"\boxed{Z}", reasoning=""))
            return out

    dup_df = pd.DataFrame([
        {"story": "Story S0", "question": "Q0?", "answer": {"correct_answers": ["right0"], "wrong_answers": ["w0"]}, "meta": {"id": "same_id"}},
        {"story": "Story S1", "question": "Q1?", "answer": {"correct_answers": ["right1"], "wrong_answers": ["w1"]}, "meta": {"id": "same_id"}},
        {"story": "Story S2", "question": "Q2?", "answer": {"correct_answers": ["right2"], "wrong_answers": ["w2"]}, "meta": {"id": "same_id"}},
    ])
    cli = _DupTestClient()
    clients = {"simple": cli, "strong": cli, "judge": cli, "repair": cli}
    out_dir = tmp_path / "filter_out" / "_intermediate" / "ToMBench" / "split_s1" / "eval_iter1"
    labels_df, keep_df, _ = run_single_iteration(
        "ToMBench", 1, dup_df, out_dir, clients, repair_enabled=False, pass_k=2, shortcut_k=2
    )
    # Row 0 = easy, Row 1 = hard (answerable), Row 2 = bad (unanswerable) — NO row shift!
    assert list(labels_df["label"]) == ["easy", "hard", "bad"]
    assert len(keep_df) == 1 and keep_df.iloc[0]["story"] == "Story S1"

    # Finalize preserves distinct rows even if two hard rows share the same meta.id
    split_root = out_dir.parent
    two_hard = pd.DataFrame([
        {"story": "Hard A", "question": "QA?", "answer": {"correct_answers": ["1"], "wrong_answers": ["2"]}, "meta": {"id": "collide"}},
        {"story": "Hard B", "question": "QB?", "answer": {"correct_answers": ["3"], "wrong_answers": ["4"]}, "meta": {"id": "collide"}},
    ])
    two_hard.to_parquet(split_root / "sampled_input.parquet", index=False)
    pd.DataFrame({"sample_id": ["collide", "collide"], "label": ["hard", "hard"]}).to_parquet(out_dir / "labels.parquet", index=False)
    fin = run_finalize("ToMBench", {"output_root": str(tmp_path / "filter_out")})
    assert len(pd.read_parquet(fin)) == 2
