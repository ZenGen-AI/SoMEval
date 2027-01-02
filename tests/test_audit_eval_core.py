"""Regression tests for core evaluation, scoring v1/v2, tasks, and security fixes."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.agent_contract import normalize_prediction, validate_prediction
from src.evaluation.choice_extraction import extract_choices
from src.evaluation.data import build_sample_id, load_standardized_data, normalize_text_list
from src.evaluation.judge import rule_judge_grouped, rule_judge_mcq
from src.evaluation.open_judge import (
    OpenJudgeContext,
    RubricResult,
    _f1_score,
    _judge_f1,
    _judge_rubric,
    max_f1,
    resolve_rubric_judge_config,
)
from src.evaluation.paths import average_metrics, find_latest_experiment_dir, save_config
from src.evaluation.pipeline import run_metric_stage, run_standardized_qa_task
from src.evaluation.prediction import predict_records
from src.evaluation.prompts import (
    build_option_bundle,
    build_prompt,
    extract_boxed,
    extract_record_choice,
)
from src.evaluation.protocols import (
    DEFAULT_SCORING_VERSION,
    LEGACY_SCORING_VERSION,
    extract_cot,
    extract_direct,
    find_all_boxed,
    record_scoring_version,
)
from src.evaluation.storage import serialize_llm_response, write_prediction_file
from src.evaluation.voting import vote_collapse
from src.llm.client import LLMResponse


class _ConstantClient:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self.content = content
        self.finish_reason = finish_reason
        self.seen_payloads = []

    def batch_generate(self, prompts, desc="", system_prompts=None, payloads=None):
        if payloads is not None:
            self.seen_payloads.extend(payloads)
        return [
            LLMResponse(content=self.content, reasoning="", finish_reason=self.finish_reason)
            for _ in prompts
        ]


def _mcq_sample(sid: str, n_correct: int = 1):
    correct = [f"right-{i}" for i in range(n_correct)]
    wrong = [f"wrong-{i}" for i in range(4 - n_correct)]
    return {
        "sample_id": sid,
        "story": f"Story {sid}",
        "question": f"Question {sid}?",
        "answer": {"correct_answers": correct, "wrong_answers": wrong},
        "meta": {"lang": "en"},
    }


def test_p0_1_del_tom_deterministic_per_sample_shuffle_eliminates_position_leak():
    samples = [_mcq_sample(f"s-{i}") for i in range(25)]
    client = _ConstantClient(r"\boxed{A}")
    records = predict_records(
        samples=samples,
        dataset_name="ToMBench",
        client=client,
        repeats=3,
        protocol="del_tom",
    )
    assert len(records) == 75
    assert all(r["scoring_version"] == DEFAULT_SCORING_VERSION for r in records)

    # Same sample has identical option_map across all repeats (voting alignment preserved)
    by_sid = {}
    for rec in records:
        by_sid.setdefault(rec["sample_id"], []).append(rec)
    for sid, group in by_sid.items():
        assert len({json.dumps(r["options"], sort_keys=True) for r in group}) == 1
        assert len({tuple(r["correct_letters"]) for r in group}) == 1

    # Across 25 samples, correct answer letter is NOT stuck at 'A'
    first_letters = {group[0]["correct_letters"][0] for group in by_sid.values()}
    assert len(first_letters) > 1
    _, judged = vote_collapse(records)
    correct_count = sum(1 for r in judged if r["is_correct"])
    assert correct_count < len(samples)


def test_p0_2_legacy_protocol_none_does_not_fall_back_to_del_tom_voting(tmp_path, monkeypatch):
    exp_dir = tmp_path / "ToMBench" / "Qwen/Qwen3-32B" / "exp_legacy"
    exp_dir.mkdir(parents=True)
    # Two repeats with different shuffled option maps; both are actually correct!
    records = [
        {
            "sample_id": "s0",
            "sample_index": 0,
            "repeat": 0,
            "story": "S",
            "question": "Q",
            "correct_answers": ["yes"],
            "wrong_answers": ["no"],
            "prompt_type": "mcq_single",
            "prompt": "P0",
            "options": {"A": "yes", "B": "no"},
            "correct_letters": ["A"],
            "wrong_letters": ["B"],
            "shuffle_seed": 1,
            "meta": {"lang": "en"},
            "pred": {"content": r"\boxed{A}", "reasoning": ""},
            "protocol": None,
            "extractor": "legacy",
        },
        {
            "sample_id": "s0",
            "sample_index": 0,
            "repeat": 1,
            "story": "S",
            "question": "Q",
            "correct_answers": ["yes"],
            "wrong_answers": ["no"],
            "prompt_type": "mcq_single",
            "prompt": "P1",
            "options": {"A": "no", "B": "yes"},
            "correct_letters": ["B"],
            "wrong_letters": ["A"],
            "shuffle_seed": 2,
            "meta": {"lang": "en"},
            "pred": {"content": r"\boxed{B}", "reasoning": ""},
            "protocol": None,
            "extractor": "legacy",
        },
    ]
    write_prediction_file(exp_dir, records)
    save_config(exp_dir, {"dataset": "ToMBench", "path": "ToMBench/test"}, {"protocol": "original"})

    # Even if experiment_config sets protocol="del_tom", records[0]["protocol"] is explicitly None.
    task_cfg_path = tmp_path / "config.yaml"
    task_cfg_path.write_text("dataset: ToMBench\npath: ToMBench/test\n", encoding="utf-8")
    exp_cfg_path = tmp_path / "exp_cfg.yaml"
    exp_cfg_path.write_text(
        "stage: metric\n"
        "protocol: del_tom\n"
        f"results_path: {tmp_path}\n"
        "llm:\n"
        "  model_name: Qwen/Qwen3-32B\n"
        "  api_key: dummy\n"
        "  api_url: https://example.invalid/v1\n",  # also verifies H-14 slash sanitization in log_file!
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv",
        ["run_eval.py", "--experiment-config", str(exp_cfg_path), "--exp-dir", str(exp_dir)],
    )
    run_standardized_qa_task(str(task_cfg_path))
    metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))["avg_metrics"]
    assert metrics["accuracy"] == 1.0
    # M-10: stage="metric" must not overwrite existing config.json
    saved_cfg = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["experiment_config"]["protocol"] == "original"


def test_p0_3_sample_id_zero_and_duplicate_guards():
    assert build_sample_id({"meta": {"id": 0}}, 5) == "0"
    assert normalize_text_list([0, None, "ok", ""]) == ["0", "ok"]

    dup_samples = [_mcq_sample("dup"), _mcq_sample("dup")]
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        predict_records(dup_samples, "ToMBench", _ConstantClient(r"\boxed{A}"), repeats=1)

    # Voting rejects shuffled option mismatch within the same sample_id
    mismatched = [
        {
            "sample_id": "x",
            "sample_index": 0,
            "repeat": 0,
            "prompt_type": "mcq_single",
            "options": {"A": "1", "B": "2"},
            "correct_letters": ["A"],
            "pred": {"content": r"\boxed{A}", "reasoning": ""},
            "meta": {},
            "extractor": "cot",
            "scoring_version": 2,
        },
        {
            "sample_id": "x",
            "sample_index": 0,
            "repeat": 1,
            "prompt_type": "mcq_single",
            "options": {"A": "2", "B": "1"},
            "correct_letters": ["B"],
            "pred": {"content": r"\boxed{B}", "reasoning": ""},
            "meta": {},
            "extractor": "cot",
            "scoring_version": 2,
        },
    ]
    with pytest.raises(ValueError, match="Inconsistent option mapping"):
        vote_collapse(mismatched)


def test_p0_4_versioned_boxed_nested_latex_and_no_prose_fallback():
    assert find_all_boxed(r"Answer is \boxed{\text{A}} and \boxed{\mathbf{C}}.") == ["A", "C"]
    assert extract_direct(r"\boxed{\text{A}}", scoring_version=2) == "A"
    assert extract_cot(r"Therefore \boxed{\text{A}} is correct.", scoring_version=2) == "A"
    assert extract_boxed(r"\boxed{\text{Paris}}", scoring_version=2) == "Paris"

    # Real HiToM bug: truncated prose "...line19" must NOT extract 'E' in v2
    rec_v2 = {
        "sample_id": "742",
        "prompt_type": "mcq_single",
        "options": {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"},
        "correct_letters": ["E"],
        "pred": {"content": "Step 1... checking line19", "reasoning": ""},
        "meta": {},
        "extractor": "cot",
        "scoring_version": 2,
    }
    assert rule_judge_mcq(rec_v2)["is_correct"] is False
    assert rule_judge_mcq(rec_v2)["error_reason"] == "extraction_failed"

    # Legacy v1 record without scoring_version keeps historical fallback behavior unless overridden
    rec_v1 = dict(rec_v2)
    del rec_v1["scoring_version"]
    assert record_scoring_version(rec_v1) == LEGACY_SCORING_VERSION
    assert rule_judge_mcq(rec_v1)["is_correct"] is True
    assert rule_judge_mcq(rec_v1, scoring_version=2)["is_correct"] is False

    # v2 rejects multi-letter boxed for mcq_single and handles 'A and C' for mcq_multi cleanly
    multi_rec = {
        "sample_id": "m1",
        "prompt_type": "mcq_multi",
        "options": {"A": "opt1", "B": "opt2", "C": "opt3"},
        "correct_letters": ["A", "C"],
        "pred": {"content": r"\boxed{A and C}", "reasoning": ""},
        "meta": {},
        "extractor": "cot",
        "scoring_version": 2,
    }
    assert extract_record_choice(multi_rec, multi_rec["pred"]["content"]) == ["A", "C"]
    assert rule_judge_mcq(multi_rec)["is_correct"] is True


def test_p0_5_choice_extraction_edge_cases():
    opts = {"A": "是", "B": "否", "C": "无法确定", "D": "其他", "E": "补充"}
    # False positives eliminated
    assert extract_choices(r"I cannot answer \boxed{A}", opts, multiple=False) is None
    assert extract_choices(r"无法回答：\boxed{A}", opts, multiple=False) is None
    assert extract_choices(r"不选：\boxed{A}", opts, multiple=False) is None
    assert extract_choices(r"排除：\boxed{A}", opts, multiple=False) is None
    assert extract_choices(r"\boxed{Be}", opts, multiple=True) is None
    assert extract_choices(r"<think>\boxed{B}</think>\boxed{A}", opts, multiple=False, prefer_first=True) == "A"

    # False negatives recovered (and contradictory tail still rejected!)
    assert extract_choices(r"$\boxed{A}$, $\boxed{E}$", opts, multiple=True) == ["A", "E"]
    assert extract_choices(r"\(\boxed{A}\)、\(\boxed{E}\)", opts, multiple=True) == ["A", "E"]
    assert extract_choices(r"$\boxed{A}$（是）", opts, multiple=False) == "A"
    assert extract_choices(r"$\boxed{A}$（否）", opts, multiple=False) is None
    assert extract_choices("最终答案：**A**", opts, multiple=False) == "A"
    assert extract_choices("最终答案：$A$", opts, multiple=False) == "A"
    assert extract_choices(r"\boxed{(A)}", opts, multiple=False) == "A"
    assert extract_choices(r"\boxed{{A}}", opts, multiple=False) == "A"


def test_p0_6_finish_reason_length_marks_truncated_in_v2_only():
    ser = serialize_llm_response(LLMResponse(content=r"\boxed{A}", reasoning="", finish_reason="length"))
    assert ser["finish_reason"] == "length"

    rec_v2 = {
        "sample_id": "t1",
        "prompt_type": "mcq_single",
        "options": {"A": "right", "B": "wrong"},
        "correct_letters": ["A"],
        "pred": ser,
        "meta": {},
        "extractor": "cot",
        "scoring_version": 2,
    }
    res_v2 = rule_judge_mcq(rec_v2)
    assert res_v2["is_correct"] is False
    assert res_v2["error_reason"] == "truncated"

    # v1 preserves historical behavior
    rec_v1 = dict(rec_v2, scoring_version=1)
    assert rule_judge_mcq(rec_v1)["is_correct"] is True


def test_p0_7_f1_normalization_empty_box_and_agent_open():
    assert max_f1("“是。”", ["是"], "zh", scoring_version=2) == 1.0
    assert _f1_score("U.S.A.", "USA", "en", scoring_version=2) == 1.0
    assert _f1_score("", "A", "en", scoring_version=2) == 0.0

    rec_empty_box = {
        "sample_id": "f1-empty",
        "prompt_type": "open",
        "correct_answers": ["A"],
        "pred": {"content": r"\boxed{}", "reasoning": ""},
        "meta": {"lang": "en"},
        "extractor": "cot",
        "scoring_version": 2,
    }
    res = _judge_f1([rec_empty_box], 0.5)
    assert res[0]["is_correct"] is False
    assert res[0]["judge_score"] == 0.0

    # Agent open text is graded verbatim without secondary \boxed{} extraction
    rec_agent_open = {
        "sample_id": "f1-agent",
        "prompt_type": "open",
        "correct_answers": ["Paris"],
        "pred": {"content": "Paris (note: \\boxed{wrong})", "reasoning": ""},
        "meta": {"lang": "en"},
        "extractor": "agent",
        "scoring_version": 2,
    }
    res_agent = _judge_f1([rec_agent_open], 0.3)
    assert res_agent[0]["is_correct"] is True


def test_p0_8_rubric_judge_completeness_and_validation(monkeypatch):
    # RubricResult accepts float, rejects bool and negative
    assert RubricResult(score=7.5, reason="ok").score == 7.5
    with pytest.raises(Exception):
        RubricResult(score=True, reason="bad")
    with pytest.raises(Exception):
        RubricResult(score=-1, reason="bad")

    class _FakeJudge:
        def __init__(self, scores):
            self.scores = list(scores)
            self.calls = 0

        def batch_generate_structure(self, prompts, schema, **kwargs):
            self.calls += len(prompts)
            out = []
            for s in self.scores[: len(prompts)]:
                out.append(LLMResponse(content=None if s is None else RubricResult(score=s, reason="r"), reasoning=""))
            return out

    # 1. Empty content skips judge completely
    j1 = _FakeJudge([9])
    j2 = _FakeJudge([9])
    rubric_cfg = {"prompts": {"1.1.1": {"prompt": "Rubric for 1.1.1"}}, "key_field": "dim", "max_score": 10.0}
    ctx = OpenJudgeContext(mode="rubric", judge_clients=[j1, j2], threshold=7.5, rubric=rubric_cfg)
    empty_rec = {
        "sample_id": "q4-empty", "prompt_type": "open", "story": "S", "question": "Q",
        "pred": {"content": "   ", "reasoning": ""}, "meta": {"dim": "1.1.1", "qtype": "Q4"},
    }
    out = _judge_rubric([empty_rec], ctx)
    assert j1.calls == 0 and j2.calls == 0
    assert out[0]["error_reason"] == "content_none"

    # 2. Missing rubric marks missing_rubric without calling judge
    missing_rec = dict(empty_rec, sample_id="q4-miss", pred={"content": "answer", "reasoning": ""}, meta={"dim": "9.9.9", "qtype": "Q4"})
    out = _judge_rubric([missing_rec], ctx)
    assert j1.calls == 0
    assert out[0]["error_reason"] == "missing_rubric"

    # 3. Partial dual-judge failure marks incomplete_judgment instead of single-judge promotion
    j1 = _FakeJudge([9])
    j2 = _FakeJudge([None])
    ctx2 = OpenJudgeContext(mode="rubric", judge_clients=[j1, j2], threshold=7.5, rubric=rubric_cfg)
    valid_rec = dict(empty_rec, sample_id="q4-ok", pred={"content": "good answer", "reasoning": ""})
    out = _judge_rubric([valid_rec], ctx2)
    assert out[0]["is_correct"] is False
    assert out[0]["judge_score"] is None
    assert out[0]["partial_judge_error"] is True
    assert out[0]["error_reason"] == "incomplete_judgment"
    assert out[0]["judge1_score"] == 9.0
    assert out[0]["judge2_score"] is None

    # 4. Out-of-range judge score (> max_score) rejected
    j_bad = _FakeJudge([85])
    ctx3 = OpenJudgeContext(mode="rubric", judge_clients=[j_bad], threshold=7.5, rubric=rubric_cfg)
    out = _judge_rubric([valid_rec], ctx3)
    assert out[0]["is_correct"] is False
    assert out[0]["error_reason"] == "invalid_judge_score"

    # 5. resolve_rubric_judge_config: judge2-only doesn't read JUDGE1 env, max_tokens=None safe, $VAR caught
    monkeypatch.setenv("SOMBENCH_JUDGE2_API_KEY", "k2")
    monkeypatch.setenv("SOMBENCH_JUDGE2_API_URL", "https://example.invalid/v1")
    monkeypatch.setenv("SOMBENCH_JUDGE1_API_KEY", "wrong-k1")
    resolved = resolve_rubric_judge_config({"judge2": {"model_name": "m2", "max_tokens": None}})
    assert len(resolved["judges"]) == 1
    assert resolved["judges"][0]["model_name"] == "m2"
    assert resolved["judges"][0]["api_key"] == "k2"
    with pytest.raises(ValueError, match="Unresolved"):
        resolve_rubric_judge_config({"judge1": {"model_name": "$MISSING_UNBRACED_VAR", "api_key": "k", "api_url": "https://x"}})


def test_p0_9_agent_mcq_grouped_end_to_end_and_contract():
    # Agent contract checks
    ok, _ = validate_prediction("mcq_single", "A\n")
    assert not ok
    subs = [
        {"question": "Q1", "options": {"A": "x", "B": "y"}},
        {"question": "Q2", "options": {"A": "m", "B": "n"}},
    ]
    assert validate_prediction("mcq_grouped", ["A"], sub_questions=subs)[0] is False
    assert validate_prediction("mcq_grouped", ["A", "Z"], sub_questions=subs)[0] is False
    assert validate_prediction("mcq_grouped", ["A", "A"], sub_questions=subs)[0] is True
    assert normalize_prediction("mcq_grouped", ["A", "A"], sub_questions=subs) == ["A", "A"]

    # generate_predictions in agent mode sends sanitized sub_questions & grades duplicate letters
    grouped_sample = {
        "sample_id": "eu-1",
        "story": "Emotion story",
        "question": "",
        "answer": {"correct_answers": [], "wrong_answers": []},
        "meta": {
            "prompt_type_override": "mcq_grouped",
            "lang": "en",
            "sub_questions": [
                {"subtype": "emotion", "question": "Q1", "_raw_answer": {"correct_answers": ["joy"], "wrong_answers": ["sad"]}},
                {"subtype": "cause", "question": "Q2", "_raw_answer": {"correct_answers": ["win"], "wrong_answers": ["loss"]}},
            ],
        },
    }
    client = _ConstantClient("A,A")
    records = predict_records([grouped_sample], "EmoBench", client, repeats=1, agent_mode=True)
    assert len(client.seen_payloads) == 1
    sent_subs = client.seen_payloads[0]["sub_questions"]
    assert len(sent_subs) == 2
    assert all("correct_letters" not in s and "_raw_answer" not in s for s in sent_subs)
    assert all("_raw_answer" not in s for s in records[0]["meta"]["sub_questions"])

    # Match exact correct letters via agent extractor (including duplicate letters)
    corr_pair = [s["correct_letters"][0] for s in records[0]["meta"]["sub_questions"]]
    records[0]["pred"] = {"content": ",".join(corr_pair), "reasoning": ""}
    judged = rule_judge_grouped(records[0])
    assert judged["is_correct"] is True
    assert len(judged["sub_results"]) == 2


def test_p0_10_tasks_prepare_samples_and_metrics(tmp_path):
    import pandas as pd
    from tasks.EmoBench.prompt import prepare_samples as emo_prepare
    from tasks.EmoBench.metrics import compute_metrics as emo_metrics
    from tasks.HiToM.prompt import HITOM_NOTE, build_prompt as hitom_build, prepare_samples as hitom_prepare
    from tasks.FanToM.prompt import prepare_samples as fantom_prepare
    from tasks.FanToM.metrics import _snippet_id
    from tasks.TactfulToM.prompt import prepare_samples as tactful_prepare
    from tasks.SoMBench.metrics import _is_qualified
    from tasks.Belief_R.metrics import compute_metrics as belief_r_metrics
    from tasks.FictionalQA.prompt import prepare_samples as fqa_prepare
    from tasks.FictionalQA.metrics import compute_metrics as fqa_metrics

    # EmoBench: prepare_samples runs BEFORE max_samples so EU pairs aren't split
    rows = []
    for i in range(6):
        rows.append({
            "story": f"Story {i}", "question": "Emotion?",
            "answer": {"correct_answers": ["joy"], "wrong_answers": ["sad"]},
            "meta": {"id": f"e{i}", "subset": "EU", "paired_group_id": f"p{i}", "question_subtype": "emotion", "lang": "en"},
        })
        rows.append({
            "story": f"Story {i}", "question": "Cause?",
            "answer": {"correct_answers": ["win"], "wrong_answers": ["loss"]},
            "meta": {"id": f"c{i}", "subset": "EU", "paired_group_id": f"p{i}", "question_subtype": "cause", "lang": "en"},
        })
    ds_dir = tmp_path / "EmoBench"
    ds_dir.mkdir()
    pd.DataFrame(rows).to_parquet(ds_dir / "test.parquet")
    loaded = load_standardized_data(
        {"dataset": "EmoBench", "path": "EmoBench/test"},
        {"normalized_datasets_path": str(tmp_path), "max_samples": 3, "seed": 42},
    )
    assert len(loaded) == 3
    assert all(s["meta"]["prompt_type_override"] == "mcq_grouped" for s in loaded)
    assert all(len(s["meta"]["sub_questions"]) == 2 for s in loaded)

    # EmoBench eu_subquestion counts content_none/extraction_failed sub-questions in denominator (v2)
    emo_records = [
        {"sample_id": "1", "prompt_type": "mcq_grouped", "scoring_version": 2, "meta": {"subset": "EU", "sub_questions": [{"subtype": "emotion"}, {"subtype": "cause"}]}},
        {"sample_id": "2", "prompt_type": "mcq_grouped", "scoring_version": 2, "meta": {"subset": "EU", "sub_questions": [{"subtype": "emotion"}, {"subtype": "cause"}]}},
    ]
    emo_results = [
        {"sample_id": "1", "is_correct": True, "sub_results": [{"subtype": "emotion", "is_correct": True}, {"subtype": "cause", "is_correct": True}]},
        {"sample_id": "2", "is_correct": False, "error_reason": "content_none"},
    ]
    emo_m = emo_metrics(emo_records, emo_results)
    assert emo_m["dimensions"]["eu_subquestion"]["emotion"]["acc"] == 0.5
    assert emo_m["dimensions"]["eu_subquestion"]["cause"]["acc"] == 0.5

    # HiToM: HITOM_NOTE injected once (visible to agent_mode, not duplicated by build_prompt)
    h_samples = hitom_prepare([{"sample_id": "h0", "story": "1. A enters.", "question": "Where?", "answer": {"correct_answers": ["x"], "wrong_answers": ["y"]}, "meta": {"lang": "en"}}])
    assert HITOM_NOTE in h_samples[0]["story"]
    h_prompt = hitom_build(h_samples[0], {"A": "x", "B": "y"})
    assert h_prompt.count("Note:") == 1

    # FanToM: *_list gets mcq_multi override, snippet_id=0 preserved
    f_samples = fantom_prepare([{
        "sample_id": "f0", "story": "Long", "question": "Who knows?",
        "answer": {"correct_answers": ["Alice"], "wrong_answers": ["Bob"]},
        "meta": {"question_type": "infoAccessibilityQA_list", "short_context": "Short", "target": None, "snippet_id": 0},
    }])
    assert f_samples[0]["meta"]["prompt_type_override"] == "mcq_multi"
    assert "None" not in f_samples[0]["story"]
    assert _snippet_id({"meta": {"snippet_id": 0}}) == "0"

    # TactfulToM: list question_type gets mcq_multi override
    t_samples = tactful_prepare([{"sample_id": "t0", "story": "S", "question": "Q", "answer": {"correct_answers": ["A"], "wrong_answers": ["B"]}, "meta": {"question_type": "info_list"}}])
    assert t_samples[0]["meta"]["prompt_type_override"] == "mcq_multi"

    # SoMBench: explicit review_pass=None counts as qualified
    assert _is_qualified({"meta": {"review_pass": None}}) is True
    assert _is_qualified({"meta": {"review_pass": False}}) is False

    # Belief_R: BREU doesn't halve when one split is empty
    br = belief_r_metrics(
        [{"sample_id": "1", "prompt_type": "mcq_single", "meta": {"step": "belief_update"}}],
        [{"sample_id": "1", "is_correct": True}],
    )
    assert br["dimensions"]["belief_reasoning"]["BREU"]["acc"] == 1.0

    # FictionalQA: multi-ref open item gets prompt_type_override="open", NaN filtered out
    fqa_s = fqa_prepare([{"sample_id": "q0", "story": "S", "question": "Q", "answer": {"correct_answers": ["a", "b"], "wrong_answers": []}, "meta": {}}])
    assert fqa_s[0]["meta"]["prompt_type_override"] == "open"
    fqa_m = fqa_metrics(
        [
            {"sample_id": "1", "prompt_type": "open", "meta": {"blind_grade_avg": float("nan")}},
            {"sample_id": "2", "prompt_type": "open", "meta": {"blind_grade_avg": 0.4}},
        ],
        [
            {"sample_id": "1", "is_correct": True},
            {"sample_id": "2", "is_correct": False},
        ],
    )
    assert fqa_m["dimensions"]["grading"]["blind"]["acc"] == 0.4


def test_security_and_paths_and_prompts_dedup(tmp_path):
    # H-13: save_config strips nested secrets inside agent_config
    save_config(
        tmp_path,
        {"dataset": "ToMBench", "path": "ToMBench/test"},
        {
            "llm_config": {"api_key": "top-secret", "model_name": "m"},
            "agent_config": {"api_key": "agent-secret", "api_url": "https://secret.invalid", "base_url": "https://b", "model_name": "m"},
        },
    )
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    exp_saved = saved["experiment_config"]
    assert "api_key" not in exp_saved["llm_config"]
    assert "api_key" not in exp_saved["agent_config"]
    assert "api_url" not in exp_saved["agent_config"]
    assert "base_url" not in exp_saved["agent_config"]

    # M-15: average_metrics skips leading None and bool; find_latest_experiment_dir ignores files
    avg = average_metrics([{"score": None, "flag": True}, {"score": 0.8, "flag": False}])
    assert avg["score"] == 0.8
    assert "flag" not in avg

    exp_parent = tmp_path / "ToMBench" / "m"
    exp_parent.mkdir(parents=True)
    (exp_parent / "exp_99999999_999999").write_text("not a dir", encoding="utf-8")
    real_dir = exp_parent / "exp_20260101_000000"
    real_dir.mkdir()
    assert find_latest_experiment_dir("ToMBench", "m", str(tmp_path)) == real_dir

    # prompts.py: deduplicate options & strip overlap between correct and wrong; respect include_instruction=False for open
    opts, corr, wrong, _ = build_option_bundle("ToMBench", "s1", {"correct_answers": ["yes", "yes"], "wrong_answers": ["yes", "no", "no"]}, 0)
    assert len(opts) == 2 and len(corr) == 1 and len(wrong) == 1
    p_open = build_prompt({"story": "S", "question": "Q", "answer": {"correct_answers": ["a"], "wrong_answers": []}, "meta": {"lang": "en"}}, None, include_instruction=False)
    assert "boxed" not in p_open
