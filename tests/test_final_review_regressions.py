"""Mandatory 6-suite regression tests for Three-Party Final Review blockers (F-01..F-17)."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from pydantic import BaseModel, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ============================================================================
# Suite 1: 07d5950 v1 vs v2 differential matrix (F-01, F-02, protocols)
# ============================================================================


def test_suite1_v1_vs_v2_option_aware_grouped_and_non_sombench_mcq():
    from src.evaluation.choice_extraction import extract_choices
    from src.evaluation.judge import rule_judge_grouped, rule_judge_mcq
    from src.evaluation.prompts import extract_record_choice
    from src.evaluation.protocols import normalize_scoring_version
    from src.evaluation.voting import vote_collapse

    opts = {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta", "E": "Epsilon"}

    # 1. Historical v1 option_aware fidelity (exact 07d5950 behavior):
    #    \boxed{(A)} was None in v1 and 'A' in v2;
    #    "I cannot answer \boxed{A}" was 'A' in v1 and None in v2.
    assert extract_choices(r"\boxed{(A)}", opts, multiple=False, scoring_version=1) is None
    assert extract_choices(r"\boxed{(A)}", opts, multiple=False, scoring_version=2) == "A"
    assert extract_choices(r"I cannot answer \boxed{A}", opts, multiple=False, scoring_version=1) == "A"
    assert extract_choices(r"I cannot answer \boxed{A}", opts, multiple=False, scoring_version=2) is None

    # Record-level routing respects scoring_version=1 on option_aware
    rec_v1_paren = {
        "prompt_type": "mcq_single",
        "extractor": "option_aware",
        "options": opts,
        "correct_letters": ["A"],
        "pred": {"content": r"\boxed{(A)}", "reasoning": ""},
    }
    rec_v1_refusal = {
        "prompt_type": "mcq_single",
        "extractor": "option_aware",
        "options": opts,
        "correct_letters": ["A"],
        "pred": {"content": r"I cannot answer \boxed{A}", "reasoning": ""},
    }
    assert extract_record_choice(rec_v1_paren, r"\boxed{(A)}", scoring_version=1) is None
    assert extract_record_choice(rec_v1_paren, r"\boxed{(A)}", scoring_version=2) == "A"
    assert extract_record_choice(rec_v1_refusal, r"I cannot answer \boxed{A}", scoring_version=1) == "A"
    assert extract_record_choice(rec_v1_refusal, r"I cannot answer \boxed{A}", scoring_version=2) is None

    # 2. v2 Chinese negation prefixes, "No answer", and \& separator
    assert extract_choices(r"因此排除：\boxed{A}", opts, multiple=False, scoring_version=2) is None
    assert extract_choices(r"答案不是：\boxed{A}", opts, multiple=False, scoring_version=2) is None
    assert extract_choices(r"No answer \boxed{A}", opts, multiple=False, scoring_version=2) is None
    assert extract_choices(r"\boxed{A\&E}", opts, multiple=True, scoring_version=2) == ["A", "E"]

    # 3. Grouped agent v1 vs v2 freeze
    grp_rec = {
        "sample_id": "g-1",
        "prompt_type": "mcq_grouped",
        "extractor": "agent",
        "meta": {
            "sub_questions": [
                {"options": {"A": "x", "B": "y"}, "correct_letters": ["A"]},
                {"options": {"A": "p", "B": "q"}, "correct_letters": ["B"]},
            ]
        },
        "pred": {"content": ["A", "B"], "reasoning": ""},
    }
    # v1 ignores agent list shortcut and treats stringified "['A', 'B']" as extraction_failed
    assert rule_judge_grouped(grp_rec, scoring_version=1)["is_correct"] is False
    assert rule_judge_grouped(grp_rec, scoring_version=2)["is_correct"] is True

    # 4. Non-SoMBench v2 MCQ routing: "Therefore \boxed{\text{A}} is correct." MUST pass
    #    in rule_judge_mcq AND vote_collapse, while out-of-range \boxed{Z} MUST fail!
    non_som_rec = {
        "sample_id": "tb-1",
        "dataset": "ToMBench",
        "prompt_type": "mcq_single",
        "extractor": "cot",
        "scoring_version": 2,
        "options": {"A": "yes", "B": "no"},
        "correct_letters": ["A"],
        "pred": {"content": r"Therefore \boxed{\text{A}} is correct.", "reasoning": ""},
    }
    res_ok = rule_judge_mcq(non_som_rec, scoring_version=2)
    assert res_ok["is_correct"] is True

    non_som_multiline = dict(non_som_rec, pred={"content": "Step 1.\n\\boxed{\\text{A}}\nHope this helps!", "reasoning": ""})
    assert rule_judge_mcq(non_som_multiline, scoring_version=2)["is_correct"] is True

    non_som_oor = dict(non_som_rec, pred={"content": r"Therefore \boxed{Z} is correct.", "reasoning": ""})
    res_oor = rule_judge_mcq(non_som_oor, scoring_version=2)
    assert res_oor["is_correct"] is False and res_oor["error_reason"] == "extraction_failed"

    # vote_collapse with 3 repeats of non-SoMBench sentence-wrapped boxed answer
    vote_recs = [dict(non_som_rec, repeat=r) for r in range(3)]
    _collapsed, voted = vote_collapse(vote_recs, scoring_version=2)
    assert len(voted) == 1 and voted[0]["is_correct"] is True and voted[0]["extracted"] == "A"

    # All-truncated repeats in vote_collapse report error_reason="truncated"
    trunc_recs = [
        dict(non_som_rec, repeat=r, pred={"content": r"\boxed{A}", "reasoning": "", "finish_reason": "length"})
        for r in range(3)
    ]
    _collapsed_t, voted_trunc = vote_collapse(trunc_recs, scoring_version=2)
    assert voted_trunc[0]["is_correct"] is False
    assert voted_trunc[0]["error_reason"] == "truncated"

    # 5. normalize_scoring_version rejects bool & float
    assert normalize_scoring_version(1) == 1
    assert normalize_scoring_version("2") == 2
    for bad in (True, False, 2.5, 1.0, 0, 3):
        with pytest.raises(ValueError):
            normalize_scoring_version(bad)


# ============================================================================
# Suite 2: Open judge 3 modes x truncation x draft JSON x rubric x env (F-03..F-07)
# ============================================================================


def test_suite2_open_judge_truncation_draft_json_rubric_env_and_think(tmp_path, monkeypatch):
    from src import runner
    from src.config import resolve_model_config
    from src.evaluation.open_judge import (
        OpenJudgeContext,
        RubricResult,
        build_open_ctx,
        judge_open,
        resolve_rubric_judge_config,
    )
    from src.llm.client import LLMClient, LLMResponse
    from src.llm.llm_utils import extract_json
    from src.llm.structure_client import StructureClient

    # 1. All 3 open modes intercept finish_reason=="length" in v2 WITHOUT invoking judge clients
    class _ForbiddenJudge:
        model = "forbidden-judge"

        def batch_generate(self, *args, **kwargs):
            raise AssertionError("judge client should not be invoked for truncated v2 records")

        def batch_generate_structure(self, *args, **kwargs):
            raise AssertionError("rubric judge should not be invoked for truncated v2 records")

    trunc_record = {
        "sample_id": "open-trunc",
        "prompt_type": "open",
        "story": "Story",
        "question": "What happened?",
        "correct_answers": ["Paris"],
        "pred": {"content": r"\boxed{Paris}", "reasoning": "cut off", "finish_reason": "length"},
        "meta": {"lang": "en", "q4_dimension": "1.1"},
        "scoring_version": 2,
    }
    # f1
    r_f1 = judge_open([trunc_record], OpenJudgeContext(mode="f1"), scoring_version=2)
    assert r_f1[0]["is_correct"] is False and r_f1[0]["error_reason"] == "truncated"
    # llm_simple
    r_simple = judge_open(
        [trunc_record],
        OpenJudgeContext(mode="llm_simple", judge_clients=[_ForbiddenJudge()]),
        scoring_version=2,
    )
    assert r_simple[0]["is_correct"] is False and r_simple[0]["error_reason"] == "truncated"
    # rubric
    rubric_cfg = {"prompts": {"1.1": "Grade: {story} {question} {prediction} {reference}"}, "key_field": "q4_dimension"}
    r_rubric = judge_open(
        [trunc_record],
        OpenJudgeContext(mode="rubric", judge_clients=[_ForbiddenJudge()], threshold=7.5, rubric=rubric_cfg),
        scoring_version=2,
    )
    assert r_rubric[0]["is_correct"] is False and r_rubric[0]["error_reason"] == "truncated"

    # 2. llm_simple rejects empty \boxed{} prediction WITHOUT invoking judge
    empty_box_rec = dict(trunc_record, pred={"content": r"Reasoning... \boxed{}", "reasoning": "", "finish_reason": "stop"})
    r_empty_box = judge_open(
        [empty_box_rec],
        OpenJudgeContext(mode="llm_simple", judge_clients=[_ForbiddenJudge()]),
        scoring_version=2,
    )
    assert r_empty_box[0]["is_correct"] is False
    assert r_empty_box[0]["error_reason"] == "extraction_failed"

    ok_open_rec = dict(trunc_record, pred={"content": "Paris", "reasoning": "", "finish_reason": "stop"})

    # 3. extract_json rejects truncated draft JSON & root arrays, accepts valid outer object
    assert extract_json('{"draft":{"score":9},"score":') is None
    assert extract_json('[{"score": 9}]') is None
    assert extract_json('prefix {"draft":{"score":3},"score":8,"reason":"ok"} tail') == {
        "draft": {"score": 3},
        "score": 8,
        "reason": "ok",
    }

    # 4. StructureClient rejects finish_reason=="length" in both parse and create modes
    class _ScoreModel(BaseModel):
        score: int

    class _TruncStructAPI:
        def parse(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=_ScoreModel(score=9), reasoning_content=""), finish_reason="length")],
                usage=None,
            )

        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"score": 9}', reasoning_content=""), finish_reason="length")],
                usage=None,
            )

    sc = StructureClient(api_key="k", api_url="https://example.invalid/v1", model_name="m")
    api = _TruncStructAPI()
    sc._client = SimpleNamespace(chat=SimpleNamespace(completions=api), beta=SimpleNamespace(chat=SimpleNamespace(completions=api)))
    assert sc.generate_structure("p", _ScoreModel, mode="parse", max_retry=1).content is None
    assert sc.generate_structure("p", _ScoreModel, mode="create", max_retry=1).content is None

    # 5. RubricResult rejects None/bool, and empty rubric.prompts == {} marks missing_rubric WITHOUT calling judge
    with pytest.raises(ValidationError):
        RubricResult(score=None, reason="missing")
    with pytest.raises(ValidationError):
        RubricResult(score=True, reason="bool")

    r_missing_rubric = judge_open(
        [ok_open_rec],
        OpenJudgeContext(
            mode="rubric",
            judge_clients=[_ForbiddenJudge()],
            threshold=7.5,
            rubric={"prompts": {}, "key_field": "q4_dimension"},
        ),
        scoring_version=2,
    )
    assert r_missing_rubric[0]["is_correct"] is False
    assert r_missing_rubric[0]["error_reason"] == "missing_rubric"

    # 6. model_name env var expands BEFORE preset lookup; manual judge1-only does not append preset judge2
    monkeypatch.setenv("TEST_JUDGE_MODEL_NAME", "claude-opus-5-5")
    monkeypatch.setenv("TEST_JUDGE_KEY", "sk-secret$KEEP_LITERAL")
    monkeypatch.setenv("TEST_JUDGE_URL", "https://judge.invalid/v1")
    spec = resolve_rubric_judge_config({
        "judge1": {
            "model_name": "${TEST_JUDGE_MODEL_NAME}",
            "api_key": "${TEST_JUDGE_KEY}",
            "api_url": "${TEST_JUDGE_URL}",
        }
    })
    assert len(spec["judges"]) == 1
    assert spec["judges"][0]["model_name"] == "claude-opus-5-5"
    assert spec["judges"][0]["max_tokens"] == 32768
    assert spec["judges"][0]["timeout"] == 420.0
    assert spec["judges"][0]["api_key"] == "sk-secret$KEEP_LITERAL"

    # Single-pass $ preservation through resolve_model_config -> runner.create_llm_client & open_judge
    monkeypatch.setenv("KEEP_LITERAL", "SHOULD_NOT_EXPAND")
    resolved = resolve_model_config({
        "model_name": "m",
        "api_key": "${TEST_JUDGE_KEY}",
        "api_url": "${TEST_JUDGE_URL}",
    })
    cli = runner.create_llm_client(resolved)
    assert cli.api_key == "sk-secret$KEEP_LITERAL"

    rubric_file = tmp_path / "rubrics.json"
    rubric_file.write_text(json.dumps({"1.1": "Grade {story} {question} {prediction} {reference}"}), encoding="utf-8")
    ctx = build_open_ctx(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judge1": {
                "model_name": "${TEST_JUDGE_MODEL_NAME}",
                "api_key": "${TEST_JUDGE_KEY}",
                "api_url": "${TEST_JUDGE_URL}",
            },
            "rubric": {"prompts_file": "rubrics.json", "key_field": "q4_dimension"},
        },
        "rubric",
        task_dir=tmp_path,
    )
    assert len(ctx.judge_clients) == 1
    assert ctx.judge_clients[0].api_key == "sk-secret$KEEP_LITERAL"

    # Also verify llm_simple preserves single-pass $ secret when loaded via load_yaml_config
    from src.config import load_yaml_config
    simple_cfg_path = tmp_path / "simple_task.yaml"
    simple_cfg_path.write_text(
        yaml.safe_dump({
            "dataset": "ToMBench",
            "judge1": {
                "model_name": "m",
                "api_key": "${TEST_JUDGE_KEY}",
                "api_url": "${TEST_JUDGE_URL}",
            },
        }),
        encoding="utf-8",
    )
    ctx_simple = build_open_ctx(load_yaml_config(simple_cfg_path), "llm_simple")
    assert ctx_simple.judge_clients[0].api_key == "sk-secret$KEEP_LITERAL"

    # Unresolved env var fails fast in runner.create_llm_client
    monkeypatch.delenv("SOMEVAL_UNSET_CLIENT_KEY", raising=False)
    with pytest.raises(ValueError, match="api_key"):
        runner.create_llm_client({"model_name": "m", "api_key": "$SOMEVAL_UNSET_CLIENT_KEY", "api_url": "https://x/v1"})

    # 7. _split_think_content does NOT swallow visible_1 before nested <think>
    content, reasoning = LLMClient._split_think_content("preamble</think>visible_1<think>inner</think>visible_2")
    assert content == "visible_1visible_2"
    assert "preamble" in reasoning and "inner" in reasoning


# ============================================================================
# Suite 3: del_tom 8-repeat -> Feedback Stage 1 + EmoBench/prompts/tasks (F-08, F-17)
# ============================================================================


def test_suite3_del_tom_feedback_stage1_emobench_and_option_conflicts(tmp_path):
    from feedback.stage1_load_predictions import load_bad_cases_from_predictions
    from src.evaluation.data import analyze_question_types
    from src.evaluation.judge import judge_repeat
    from src.evaluation.prompts import build_option_bundle
    from src.evaluation.storage import save_metrics, write_prediction_file
    from tasks.EmoBench.prompt import prepare_samples as emobench_prepare
    from tasks.FanToM.prompt import build_prompt as fantom_build_prompt
    from tasks.FictionalQA.metrics import compute_metrics as fictional_metrics

    # 1. del_tom 8 repeats: 1 correct ('A') + 7 wrong ('B') -> voted wrong,
    #    Feedback Stage 1 MUST export ONLY the 7 wrong repeats (never _wrong_answer == _gold_answer).
    exp = tmp_path / "results" / "ToMBench" / "modelA" / "exp_deltom"
    exp.mkdir(parents=True)
    del_records = []
    for r in range(8):
        ans = "A" if r == 0 else "B"
        del_records.append({
            "sample_id": "dt-1",
            "sample_index": 0,
            "repeat": r,
            "story": "Story X",
            "question": "Question X?",
            "correct_answers": ["yes"],
            "wrong_answers": ["no"],
            "options": {"A": "yes", "B": "no"},
            "correct_letters": ["A"],
            "prompt": f"Prompt repeat {r}",
            "pred": {"content": f"\\boxed{{{ans}}}", "reasoning": f"r{r}"},
            "meta": {"ability": "belief", "lang": "en"},
            "prompt_type": "mcq_single",
            "extractor": "cot",
            "protocol": "del_tom",
            "scoring_version": 2,
        })
    write_prediction_file(exp, del_records)
    from src.evaluation.voting import vote_collapse
    _collapsed, voted_results = vote_collapse(del_records, scoring_version=2)
    assert len(voted_results) == 1 and voted_results[0]["is_correct"] is False
    save_metrics(exp, [{"accuracy": 0.0, "per_sample_results": voted_results}])

    out_dir = load_bad_cases_from_predictions(
        dataset_name="ToMBench",
        predictions_root=str(tmp_path / "results"),
        models=[{"name": "modelA", "exp": None}],
        output_dir=str(tmp_path / "bad_cases"),
    )
    bad_rows = [json.loads(line) for line in (out_dir / "bad_cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(bad_rows) == 7
    assert {r["_repeat"] for r in bad_rows} == {1, 2, 3, 4, 5, 6, 7}
    assert all(r["_wrong_answer"] != r["_gold_answer"] for r in bad_rows)
    assert all(r["_wrong_answer"] == "B" and r["_gold_answer"] == "A" for r in bad_rows)

    # 2. Legacy raw_prediction fallback & prose-only does not grab random letter
    exp_legacy = tmp_path / "results" / "ToMBench" / "modelLegacy" / "exp_1"
    exp_legacy.mkdir(parents=True)
    legacy_rec = [
        {
            "sample_id": "leg-1", "sample_index": 0, "repeat": 0,
            "story": "S", "question": "Q?",
            "correct_answers": ["yes"], "wrong_answers": ["no"],
            "options": {"A": "yes", "B": "no"}, "correct_letters": ["A"],
            "raw_prediction": r"\boxed{A}",
            "meta": {"ability": "belief", "lang": "en"}, "prompt_type": "mcq_single",
            "scoring_version": 2,
        },
        {
            "sample_id": "leg-2", "sample_index": 1, "repeat": 0,
            "story": "S2", "question": "Q2?",
            "correct_answers": ["yes"], "wrong_answers": ["no"],
            "options": {"A": "yes", "B": "no"}, "correct_letters": ["A"],
            "raw_prediction": "The answer cannot be determined from prose.",
            "meta": {"ability": "belief", "lang": "en"}, "prompt_type": "mcq_single",
            "scoring_version": 2,
        },
    ]
    write_prediction_file(exp_legacy, legacy_rec)
    out_leg = load_bad_cases_from_predictions(
        dataset_name="ToMBench",
        predictions_root=str(tmp_path / "results"),
        models=[{"name": "modelLegacy", "exp": None}],
        output_dir=str(tmp_path / "bad_legacy"),
    )
    leg_rows = [json.loads(line) for line in (out_leg / "bad_cases.jsonl").read_text(encoding="utf-8").splitlines()]
    # leg-1 was actually correct (\boxed{A} == A), only leg-2 is wrong, and prose fallback must NOT grab "A"/"B"
    assert len(leg_rows) == 1 and leg_rows[0]["sample_id"] == "leg-2"
    assert leg_rows[0]["_wrong_answer"] not in ("A", "B")
    assert "prose" in leg_rows[0]["_wrong_answer"]

    # 3. Cross-model same sample_id with mismatched question raises ValueError
    exp_m2 = tmp_path / "results" / "ToMBench" / "modelMismatch" / "exp_1"
    exp_m2.mkdir(parents=True)
    write_prediction_file(exp_m2, [{**del_records[0], "question": "COMPLETELY DIFFERENT QUESTION?"}])
    with pytest.raises(ValueError, match="question"):
        load_bad_cases_from_predictions(
            dataset_name="ToMBench",
            predictions_root=str(tmp_path / "results"),
            models=[{"name": "modelA", "exp": None}, {"name": "modelMismatch", "exp": None}],
            output_dir=str(tmp_path / "bad_mismatch"),
        )

    # 4. Zero prediction files raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_bad_cases_from_predictions(
            dataset_name="NoSuchDS",
            predictions_root=str(tmp_path / "results"),
            models=[{"name": "nobody", "exp": None}],
            output_dir=str(tmp_path / "bad_missing"),
        )

    # 5. EmoBench bilingual shared paired_group_id=0 preserves 0 & produces unique sample_ids
    emo_raw = [
        {
            "story": "English story", "question": "Emotion?",
            "answer": {"correct_answers": ["joy"], "wrong_answers": ["sad"]},
            "meta": {"subset": "EU", "paired_group_id": 0, "question_subtype": "emotion", "lang": "en"},
        },
        {
            "story": "English story", "question": "Cause?",
            "answer": {"correct_answers": ["gift"], "wrong_answers": ["rain"]},
            "meta": {"subset": "EU", "paired_group_id": 0, "question_subtype": "cause", "lang": "en"},
        },
        {
            "story": "中文故事", "question": "情绪？",
            "answer": {"correct_answers": ["开心"], "wrong_answers": ["难过"]},
            "meta": {"subset": "EU", "paired_group_id": 0, "question_subtype": "emotion", "lang": "zh"},
        },
        {
            "story": "中文故事", "question": "原因？",
            "answer": {"correct_answers": ["礼物"], "wrong_answers": ["下雨"]},
            "meta": {"subset": "EU", "paired_group_id": 0, "question_subtype": "cause", "lang": "zh"},
        },
    ]
    prepared_emo = emobench_prepare(emo_raw)
    assert len(prepared_emo) == 2
    sids = [s["sample_id"] for s in prepared_emo]
    assert len(set(sids)) == 2
    assert all(s.startswith("0") for s in sids)

    # 6. build_option_bundle rejects conflicting distractor leaving 0 distractors
    with pytest.raises(ValueError, match="conflicting wrong_answers"):
        build_option_bundle("ToMBench", "bad-opt", {"correct_answers": ["yes"], "wrong_answers": ["yes"]}, 0)

    # 7. Small task/data polish checks
    ft_prompt = fantom_build_prompt(
        {
            "story": "S",
            "question": "Target: Alice\nWho knows?",
            "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]},
            "meta": {"target_character": "Alice"},
        },
        {"A": "a", "B": "b"},
    )
    assert ft_prompt.count("Target: Alice") == 1

    fqa = fictional_metrics(
        [{"meta": {"fiction_type": "detective"}}],
        [{"is_correct": True}],
    )
    assert "detective" in fqa["dimensions"]["style"]

    qtypes = analyze_question_types([
        {"answer": {"correct_answers": ["a"], "wrong_answers": []}, "meta": {"prompt_type_override": "mcq_grouped"}},
    ])
    assert qtypes["mcq_count"] == 1 and qtypes["open_count"] == 0 and qtypes["question_type"] == "Multiple Choice"


# ============================================================================
# Suite 4: Filter cache invalidation, ID=0, partial API outage & v2 scoring (F-11, F-12)
# ============================================================================


def test_suite4_filter_cache_invalidation_zero_id_api_outage_and_v2_utils(tmp_path):
    from filter.eval.eval_passk import _BUCKET_API_ERROR, run_passk_on_df
    from filter.eval.eval_shortcut import run_shortcut_on_df
    from filter.pipeline import assign_labels, run_single_iteration
    from filter.report_summary import generate_summary_report
    from filter.utils import is_correct_mcq, is_correct_open, resolve_sample_id
    from src.llm.client import LLMResponse

    # 1. Integer 0 sample_id preserved, bool rejected
    assert resolve_sample_id({"meta": {"id": 0}}, 9) == "0"
    assert resolve_sample_id({"meta": {"id": False}}, 9) == "row_9"
    assert resolve_sample_id({"meta": {"id": "   "}}, 9) == "row_9"

    # 2. filter/utils.py v2 Chinese normalization, nested boxed MCQ, and length truncation rejection
    assert is_correct_open(LLMResponse(content=r"<think>t</think>\boxed{蓝色。}", reasoning="", finish_reason="stop"), ["蓝色"], meta={"lang": "zh"}) is True
    assert is_correct_open(LLMResponse(content=r"\boxed{蓝色}", reasoning="", finish_reason="length"), ["蓝色"], meta={"lang": "zh"}) is False
    assert is_correct_mcq("mcq_single", LLMResponse(content=r"Therefore \boxed{\text{A}}.", reasoning="", finish_reason="stop"), ["A"], options={"A": "x", "B": "y"}) is True
    assert is_correct_mcq("mcq_single", LLMResponse(content=r"\boxed{Z}", reasoning="", finish_reason="stop"), ["Z"], options={"A": "x", "B": "y"}) is False
    assert is_correct_mcq("mcq_single", LLMResponse(content=r"\boxed{A}", reasoning="", finish_reason="length"), ["A"], options={"A": "x", "B": "y"}) is False

    # 3. Partial API outage in pass@k (1/3 fails) -> api_error, NEVER all_failed/hard!
    class _PartialOutagePassK:
        def __init__(self):
            self.call = 0

        def batch_generate(self, prompts, desc="", **kwargs):
            self.call += 1
            if self.call == 1:
                return [LLMResponse(content=None, reasoning="") for _ in prompts]
            return [LLMResponse(content=r"\boxed{Z}", reasoning="", finish_reason="stop") for _ in prompts]

    df_outage = pd.DataFrame([
        {"story": "S0", "question": "Q0?", "answer": {"correct_answers": ["yes"], "wrong_answers": ["no"]}, "meta": {"id": 0}},
    ])
    pk = run_passk_on_df(df_outage, "ToMBench", k=3, simple_client=_PartialOutagePassK())
    assert pk.iloc[0]["sample_id"] == "0"
    assert pk.iloc[0]["bucket"] == _BUCKET_API_ERROR

    # 4. Shortcut no_options partial API failure -> shortcut_api_error=True, is_shortcut=False, label=api_error
    class _NoOptionsOutage:
        def batch_generate(self, prompts, desc="", **kwargs):
            if "no_options" in desc:
                return [LLMResponse(content=None, reasoning="") for _ in prompts]
            return [LLMResponse(content=r"\boxed{Z}", reasoning="", finish_reason="stop") for _ in prompts]

    sc_cli = _NoOptionsOutage()
    sc_df = run_shortcut_on_df(df_outage, "ToMBench", k=3, simple_client=sc_cli, judge_client=sc_cli)
    assert bool(sc_df.iloc[0]["shortcut_api_error"]) is True
    assert bool(sc_df.iloc[0]["is_shortcut"]) is False

    pk_partial = pd.DataFrame({"sample_id": ["0"], "__row_idx": [0], "pass_at_k": [1], "bucket": ["partial"]})
    ans_ok = pd.DataFrame({"sample_id": ["0"], "__row_idx": [0], "label": ["answerable"], "reason": ["ok"], "answerable": [True]})
    sc_df["__row_idx"] = [0]
    lbls = assign_labels(df_outage, pk_partial, ans_ok, sc_df, iter_n=1)
    assert lbls.iloc[0]["label"] == "api_error"
    assert pd.isna(lbls.iloc[0]["repair_type"]) or lbls.iloc[0]["repair_type"] is None

    # 5. Legacy subset cache without __row_idx on missing-ID rows rejected by assign_labels
    no_id_df = pd.DataFrame([
        {"story": "A", "question": "QA", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {}},
        {"story": "B", "question": "QB", "answer": {"correct_answers": ["c"], "wrong_answers": ["d"]}, "meta": {}},
    ])
    pk_full = pd.DataFrame({"sample_id": ["row_0", "row_1"], "__row_idx": [0, 1], "pass_at_k": [3, 0], "bucket": ["all_passed", "all_failed"]})
    legacy_ans_subset = pd.DataFrame({"sample_id": ["row_0"], "label": ["missing_info"], "reason": ["bad"], "answerable": [False]})
    with pytest.raises(ValueError, match="__row_idx"):
        assign_labels(no_id_df, pk_full, legacy_ans_subset, pd.DataFrame(), iter_n=1)

    # 6. run_single_iteration invalidates legacy un-fingerprinted cache AND reordered same-length input
    class _OrderedClient:
        def __init__(self):
            self.calls = 0

        def batch_generate(self, prompts, desc="", **kwargs):
            self.calls += 1
            out = []
            for p in prompts:
                if desc.startswith("answerability"):
                    lbl = "answerable" if "STORY_HARD" in p else "missing_info"
                    out.append(LLMResponse(content=json.dumps({"label": lbl, "reason": "r"}), reasoning=""))
                else:
                    if "STORY_EASY" in p:
                        letter = "A" if "A. easy_ok" in p else "B"
                        out.append(LLMResponse(content=f"\\boxed{{{letter}}}", reasoning=""))
                    else:
                        out.append(LLMResponse(content=r"\boxed{Z}", reasoning=""))
            return out

    row_easy = {"story": "STORY_EASY", "question": "QE?", "answer": {"correct_answers": ["easy_ok"], "wrong_answers": ["w"]}, "meta": {}}
    row_hard = {"story": "STORY_HARD", "question": "QH?", "answer": {"correct_answers": ["hard_ok"], "wrong_answers": ["w"]}, "meta": {}}
    out_dir = tmp_path / "iter_cache"
    out_dir.mkdir()
    # Plant a legacy un-fingerprinted cache WITHOUT __row_idx (and wrong label)
    pd.DataFrame({"sample_id": ["row_0", "row_1"], "label": ["bad", "bad"], "repair_type": ["unanswerable", "unanswerable"], "iter": [1, 1]}).to_parquet(out_dir / "labels.parquet", index=False)
    pd.DataFrame({"sample_id": ["row_0"], "label": ["missing_info"], "reason": ["stale"], "answerable": [False]}).to_parquet(out_dir / "answerability.parquet", index=False)

    cli = _OrderedClient()
    clients = {"simple": cli, "strong": cli, "judge": cli, "repair": cli}
    df_12 = pd.DataFrame([row_easy, row_hard])
    labels_12, _, _ = run_single_iteration("ToMBench", 1, df_12, out_dir, clients, repair_enabled=False, pass_k=2, shortcut_k=2)
    assert list(labels_12["label"]) == ["easy", "hard"]
    assert (out_dir / "iter_meta.json").exists()

    # Re-running with SAME input hits cache (no new LLM calls)
    prev_calls = cli.calls
    labels_cached, _, _ = run_single_iteration("ToMBench", 1, df_12, out_dir, clients, repair_enabled=False, pass_k=2, shortcut_k=2)
    assert cli.calls == prev_calls and list(labels_cached["label"]) == ["easy", "hard"]

    # Re-running with REORDERED same-length input invalidates cache and recomputes
    df_21 = pd.DataFrame([row_hard, row_easy])
    labels_21, _, _ = run_single_iteration("ToMBench", 1, df_21, out_dir, clients, repair_enabled=False, pass_k=2, shortcut_k=2)
    assert cli.calls > prev_calls
    assert list(labels_21["label"]) == ["hard", "easy"]

    # 7. filter/report_summary.py shows api_error column
    rep_root = tmp_path / "rep_root"
    ds_int = rep_root / "_intermediate" / "ToMBench"
    ds_int.mkdir(parents=True)
    (ds_int / "filter_summary.json").write_text(
        json.dumps({
            "dataset": "ToMBench",
            "splits_run": 1,
            "total_splits": 1,
            "total_keep_pool": 1,
            "split_summaries": [{
                "split": "s1",
                "iters_run": 1,
                "max_iter": 1,
                "total_keep_pool": 1,
                "label_counts_by_iter": [{
                    "iter": 1, "total": 2,
                    "label_counts": {"hard": 1, "api_error": 1},
                }],
            }],
        }),
        encoding="utf-8",
    )
    md = generate_summary_report(str(rep_root), ["ToMBench"])
    assert "| api_error |" in md
    assert "| iter1 | 2 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |" in md


# ============================================================================
# Suite 5: Agent env allowlist, secrets, nonce, malformed errors, deadlines (F-14..F-16)
# ============================================================================


def test_suite5_agent_isolation_nonce_contract_and_deadline(tmp_path, monkeypatch):
    from src.evaluation.agent_contract import is_retryable
    from src.evaluation.agent_launcher import _sanitized_local_env, _wait_subprocess_healthy
    from src.evaluation.paths import save_config
    from src.llm.agent_client import AgentClient

    # 1. Local agent allowlist preserves TOKENIZERS_PARALLELISM and strips DATABASE_URL/HTTP_PROXY/secrets
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pw@host/db")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.internal:8080")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("CUSTOM_ALLOWED", "ok-val")
    env = _sanitized_local_env("/tmp", 8123, pass_env=["CUSTOM_ALLOWED"], instance_id="nonce-123")
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["CUSTOM_ALLOWED"] == "ok-val"
    assert env["AGENT_INSTANCE_ID"] == "nonce-123"
    assert "DATABASE_URL" not in env
    assert "HTTP_PROXY" not in env
    assert "OPENAI_API_KEY" not in env

    # 2. save_config strips nested Authorization / auth_token / password while keeping max_tokens
    exp_dir = tmp_path / "exp_cfg"
    exp_dir.mkdir()
    save_config(
        exp_dir,
        dataset_config={
            "dataset": "ToMBench",
            "headers": {"Authorization": "Bearer secret-tok", "X-Custom": "safe"},
            "auth_token": "tok-123",
            "max_tokens": 32768,
        },
        experiment_config={"llm": {"api_key": "k", "password": "pw", "max_tokens": 32768}},
    )
    saved_cfg = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    saved_ds = saved_cfg["dataset_config"]
    saved_exp = saved_cfg["experiment_config"]
    assert "Authorization" not in saved_ds["headers"]
    assert saved_ds["headers"]["X-Custom"] == "safe"
    assert "auth_token" not in saved_ds
    assert saved_ds["max_tokens"] == 32768
    assert "api_key" not in saved_exp["llm"] and "password" not in saved_exp["llm"]
    assert saved_exp["llm"]["max_tokens"] == 32768

    # 3. is_retryable guards unhashable error codes
    assert is_retryable(["bad"]) is False
    assert is_retryable({"nested": 1}) is False
    assert is_retryable("MODEL_TIMEOUT") is True

    # 4. Mock HTTP server testing:
    #    - /health with stale instance_id rejected vs matching instance_id accepted
    #    - unhashable error.code=["bad"] does not crash batch_generate
    #    - retryable="false" (string!) is NOT treated as True (no retry!)
    #    - slow trickle response exceeding per_sample_timeout is rejected
    attempt_counts = {"retryable_str": 0}

    class _AdversarialHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ok", "instance_id": "stale-old-proc"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            sid = req.get("sample_id", "")
            if sid == "unhashable-code":
                body = json.dumps({"sample_id": sid, "error": {"code": ["bad"], "message": "oops"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if sid == "retryable-str-false":
                attempt_counts["retryable_str"] += 1
                body = json.dumps({"sample_id": sid, "error": {"code": "UNKNOWN", "message": "no", "retryable": "false"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if sid == "slow-trickle":
                time.sleep(0.35)
                body = json.dumps({"sample_id": sid, "prediction": "A"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except BrokenPipeError:
                    pass
                return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AdversarialHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cli = AgentClient(
            base_url=f"http://127.0.0.1:{port}",
            timeout=1.0,
            per_sample_timeout=0.15,
            max_retries=2,
            model_credentials={"api_url": "https://x", "api_key": "k", "model_name": "m"},
        )
        # Instance ID mismatch defeats stale-server health race
        assert cli.health_ok(expected_instance_id="expected-new-proc") is False
        assert cli.health_ok(expected_instance_id="stale-old-proc") is True

        class _RunningProc:
            def poll(self):
                return None

        with pytest.raises(RuntimeError, match="未就绪"):
            _wait_subprocess_healthy(
                _RunningProc(), cli, timeout=0.15, health_path="/health", expected_instance_id="expected-new-proc"
            )

        # Unhashable error.code + retryable="false" + slow-trickle all handled cleanly without crashing batch
        out = cli.batch_generate(
            ["p1", "p2", "p3"],
            payloads=[
                {"sample_id": "unhashable-code", "prompt_type": "open"},
                {"sample_id": "retryable-str-false", "prompt_type": "open"},
                {"sample_id": "slow-trickle", "prompt_type": "open"},
            ],
        )
        assert all(r.content is None for r in out)
        # retryable="false" must NOT have retried (exact 1 attempt)
        assert attempt_counts["retryable_str"] == 1
    finally:
        srv.shutdown()
        srv.server_close()

    # 5. agents/server.py exposes instance_id on /health & validates 400/422 fields
    sol_dir = tmp_path / "sol_val"
    sol_dir.mkdir()
    (sol_dir / "solution.py").write_text("def predict(sample, model):\n    return 'A'\n", encoding="utf-8")
    monkeypatch.setenv("SOLUTION_DIR", str(sol_dir))
    monkeypatch.setenv("AGENT_INSTANCE_ID", "srv-nonce-77")
    monkeypatch.delitem(sys.modules, "solution", raising=False)
    spec = importlib.util.spec_from_file_location("test_agents_server_val", REPO_ROOT / "agents" / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.delitem(sys.modules, "solution", raising=False)

    srv2 = mod.ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    port2 = srv2.server_address[1]
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port2}/health", timeout=3) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["instance_id"] == "srv-nonce-77"

        def _post(payload):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port2}/predict",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=3)
            return exc.value.code, json.loads(exc.value.read().decode("utf-8"))

        # Missing sample_id -> 400 with string sample_id=""
        code, body = _post({"prompt_type": "open"})
        assert code == 400 and body["sample_id"] == ""
        # Unknown prompt_type -> 422
        code, body = _post({"sample_id": "s1", "prompt_type": "bogus"})
        assert code == 422
        # MCQ missing options -> 400
        code, body = _post({"sample_id": "s2", "prompt_type": "mcq_single"})
        assert code == 400
        # mcq_grouped missing sub_questions -> 400
        code, body = _post({"sample_id": "s3", "prompt_type": "mcq_grouped"})
        assert code == 400
    finally:
        srv2.shutdown()
        srv2.server_close()


# ============================================================================
# Suite 6: Feedback Stage 2/3/4 cache/meta/leakage & CLI exit codes (F-09, F-10, F-13)
# ============================================================================


def test_suite6_feedback_stages_234_and_cli_exit_codes(tmp_path, monkeypatch):
    from feedback.stage2_diagnosis import DimensionDiagnosisReport, run_stage2_dimension_diagnosis
    from feedback.stage3_synthesis import (
        EmoBenchQuestionFlat,
        FanToMQuestionFlat,
        ToMBenchQuestionFlat,
        ToMBenchSynthesisOutput,
        run_stage3_synthesis,
    )
    from feedback.stage4_lsh_filter import run_stage4_lsh_filter
    from src import runner
    from src.llm.client import LLMResponse

    # 1. Stage 3 ToMBench Chinese punctuation before A., plus EmoBench & FanToM meta fields
    tb_zh = ToMBenchQuestionFlat(
        story="小明把钥匙藏了起来。",
        question="小红会去哪里找？A. 客厅 B. 卧室 C. 厨房 D. 书房",
        correct_letter="A",
        meta_ability="false_belief",
        meta_id="zh1",
    ).to_storage_dict()
    assert tb_zh["question"] == "小红会去哪里找？"
    assert tb_zh["answer"]["correct_answers"] == ["客厅"]
    assert tb_zh["answer"]["wrong_answers"] == ["卧室", "厨房", "书房"]

    # Reject incomplete options (< 4)
    with pytest.raises(ValueError, match="Failed to parse"):
        ToMBenchQuestionFlat(
            story="S", question="Q？A. one B. two", correct_letter="A", meta_ability="x", meta_id="bad"
        ).to_storage_dict()

    emo_item = EmoBenchQuestionFlat(
        story_full="故事", question="情绪？", correct_answer="喜悦",
        wrong_answer_1="悲伤", wrong_answer_2="愤怒",
        meta_id="e1", meta_question_subtype="emotion",
        meta_coarse_category="positive", meta_finegrained_category="joy",
        meta_dimension="emotion", meta_subset="EU", meta_language="zh",
    ).to_storage_dict()
    assert emo_item["meta"]["subset"] == "emotional_understanding" and emo_item["meta"]["language"] == "zh"

    ft_item = FanToMQuestionFlat(
        story_full="Full", story_summary="Short", question="Who?",
        correct_names=["Alice"], wrong_names=["Bob"],
        meta_id="s__infoAccessibilityQA_list__1", meta_question_type="infoAccessibilityQA_list", meta_order=2,
    ).to_storage_dict()
    assert ft_item["meta"]["order"] == 2

    # 2. Stage 2 legacy un-fingerprinted cache is REBUILT & corrupt lines cleaned
    s1_dir = tmp_path / "s1"
    s1_dir.mkdir()
    (s1_dir / "bad_cases.jsonl").write_text(
        json.dumps({"sample_idx": 0, "row_data": {"meta": {"ability": "belief", "lang": "en"}}, "_actual_prompt": "P", "_wrong_answer": "B", "_gold_answer": "A"}) + "\n",
        encoding="utf-8",
    )
    diag_root = tmp_path / "diag"
    diag_ds_dir = diag_root / "ToMBench"
    diag_ds_dir.mkdir(parents=True)
    # Plant legacy report WITHOUT input_fingerprint + a corrupt JSON line
    (diag_ds_dir / "dimension_reports.jsonl").write_text(
        json.dumps({"dimension": "stale_old", "common_error_patterns": ["old"]}) + "\n{corrupt_json\n",
        encoding="utf-8",
    )

    stage2_calls = [0]

    class _Stage2Fake:
        def batch_generate_structure(self, prompts, schema, **kwargs):
            stage2_calls[0] += 1
            val = DimensionDiagnosisReport(
                dimension="belief",
                common_error_patterns=["fresh"],
                primary_cognitive_operation="belief_state_update",
                recommended_synthesis_themes=["theme"],
                difficulty_distribution={"hard": 1.0},
            )
            return [LLMResponse(content=val, reasoning="") for _ in prompts]

    monkeypatch.setattr(runner, "create_llm_client", lambda cfg: _Stage2Fake())
    rep_dir = run_stage2_dimension_diagnosis(str(s1_dir), "ToMBench", {}, total_reports=1, bad_cases_per_report=1, output_dir=str(diag_root))
    assert stage2_calls[0] == 1
    rep_lines = (rep_dir / "dimension_reports.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rep_lines) == 1
    rep_obj = json.loads(rep_lines[0])
    assert rep_obj["common_error_patterns"] == ["fresh"]
    cov = json.loads((rep_dir / "dimension_coverage.json").read_text(encoding="utf-8"))
    assert cov.get("input_fingerprint")

    # 3. Stage 3 rebuilds stale candidates when dimension_reports.jsonl changes
    synth_calls = [0]

    class _Stage3Fake:
        def batch_generate_structure(self, prompts, schema, **kwargs):
            synth_calls[0] += 1
            q = ToMBenchQuestionFlat(
                story=f"Fresh story call {synth_calls[0]}.",
                question="Where? A. box B. bag C. cup D. mat",
                correct_letter="A",
                meta_ability="belief",
                meta_id="m0",
            )
            return [LLMResponse(content=ToMBenchSynthesisOutput(questions=[q]), reasoning="") for _ in prompts]

    monkeypatch.setattr(runner, "create_llm_client", lambda cfg: _Stage3Fake())
    raw_dir = tmp_path / "synth_raw"
    out1 = run_stage3_synthesis(str(rep_dir), "ToMBench", {}, samples_per_report=1, output_dir=str(raw_dir), model_name="m1")
    assert synth_calls[0] == 1
    # Same reports -> resume skips LLM call
    run_stage3_synthesis(str(rep_dir), "ToMBench", {}, samples_per_report=1, output_dir=str(raw_dir), model_name="m1")
    assert synth_calls[0] == 1
    # Mutate reports -> Stage 3 detects reports_sha256 mismatch and rebuilds
    rep_obj["recommended_synthesis_themes"] = ["brand_new_theme"]
    (rep_dir / "dimension_reports.jsonl").write_text(json.dumps(rep_obj) + "\n", encoding="utf-8")
    out2 = run_stage3_synthesis(str(rep_dir), "ToMBench", {}, samples_per_report=1, output_dir=str(raw_dir), model_name="m1")
    assert synth_calls[0] == 2
    assert "Fresh story call 2." in out2.read_text(encoding="utf-8")

    # 4. Stage 4 per-target-task empty test index rejection EVEN WHEN another task (BigToM) has test parquets,
    #    nested rglob discovery, and empty-candidate stale parquet cleanup
    test_root = tmp_path / "test_root"
    other_nested = test_root / "BigToM" / "nested"
    other_nested.mkdir(parents=True)
    pd.DataFrame([{"story": "Other task held out story.", "question": "Q", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "o1"}}]).to_parquet(
        other_nested / "test.parquet"
    )
    fb_out = tmp_path / "fb_out"
    raw_tb = fb_out / "_intermediate" / "synth_raw" / "ToMBench" / "candidates_m1.jsonl"
    raw_tb.parent.mkdir(parents=True)
    raw_tb.write_text(out2.read_text(encoding="utf-8"), encoding="utf-8")
    # Global index is non-empty (BigToM has rows), yet ToMBench itself has NO test parquet -> must raise mentioning ToMBench!
    with pytest.raises(RuntimeError, match="ToMBench"):
        run_stage4_lsh_filter({"leakage_guard": {"test_root": str(test_root)}}, [{"name": "ToMBench"}], fb_out)

    # Now add nested test parquet for ToMBench, empty raw candidates -> stale final parquet & dropped log MUST be deleted!
    tb_nested = test_root / "ToMBench" / "sub"
    tb_nested.mkdir(parents=True)
    pd.DataFrame([{"story": "Held out ToMBench story.", "question": "Q", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "t1"}}]).to_parquet(
        tb_nested / "part.parquet"
    )
    stale_pq = fb_out / "datasets" / "ToMBench.parquet"
    stale_pq.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"story": "stale"}]).to_parquet(stale_pq)
    stale_drop = fb_out / "_intermediate" / "synth_clean" / "ToMBench" / "synthetic_dropped_test.jsonl"
    stale_drop.parent.mkdir(parents=True, exist_ok=True)
    stale_drop.write_text("{}\n", encoding="utf-8")
    raw_tb.unlink()  # Missing raw candidates
    stats = run_stage4_lsh_filter({"leakage_guard": {"test_root": str(test_root)}}, [{"name": "ToMBench"}], fb_out)
    assert stats["ToMBench"]["synth_clean"] == 0
    assert not stale_pq.exists()
    assert not stale_drop.exists()

    # 5. CLI exit codes: run_filter returns 1 on missing input dir or all-splits-fail
    import run_filter
    import filter.base as fbase
    import filter.pipeline as fpipe

    cfg_filter = tmp_path / "filter_missing.yaml"
    entry = {"api_key": "k", "api_url": "https://x/v1"}
    cfg_filter.write_text(yaml.safe_dump({
        "datasets": ["MissingDS"],
        "models": {"strong": {**entry, "model_name": "s"}, "simple": {**entry, "model_name": "m"}},
        "paths": {"input_root": str(tmp_path / "no_input"), "output_root": str(tmp_path / "f_out")},
    }), encoding="utf-8")
    monkeypatch.setattr(fbase, "_CONFIG_PATH", fbase._CONFIG_PATH)
    monkeypatch.setattr(run_filter, "_setup_logging", lambda: None)
    monkeypatch.setattr(sys, "argv", ["run_filter.py", "--config", str(cfg_filter)])
    assert run_filter.main() == 1

    # All splits fail inside run_filter_loop_all_splits -> run_filter returns 1
    in_fail = tmp_path / "fail_in" / "FailDS"
    in_fail.mkdir(parents=True)
    pd.DataFrame([{"story": "S", "question": "Q", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "1"}}]).to_parquet(
        in_fail / "train.parquet"
    )
    cfg_fail = tmp_path / "filter_fail.yaml"
    cfg_fail.write_text(yaml.safe_dump({
        "datasets": ["FailDS"],
        "models": {"strong": {**entry, "model_name": "s"}, "simple": {**entry, "model_name": "m"}},
        "paths": {"input_root": str(tmp_path / "fail_in"), "output_root": str(tmp_path / "f_out2")},
    }), encoding="utf-8")
    monkeypatch.setattr(fpipe, "_build_clients", lambda: {})
    monkeypatch.setattr(fpipe, "run_filter_loop", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(sys, "argv", ["run_filter.py", "--config", str(cfg_fail)])
    assert run_filter.main() == 1

    # 6. run_feedback returns non-zero when stage inputs are missing or summary generation fails
    import run_feedback
    import feedback.report_summary as fb_report

    cfg_fb_miss = tmp_path / "fb_miss.yaml"
    cfg_fb_miss.write_text(yaml.safe_dump({
        "stage": "diagnose",
        "output_path": str(tmp_path / "fb_miss_out"),
        "synthesis_model": {"model_name": "m", "api_key": "k", "api_url": "https://x/v1"},
        "synthesis_datasets": [{"name": "ToMBench"}],
    }), encoding="utf-8")
    assert run_feedback.run_pipeline(str(cfg_fb_miss)) == 1

    # Summary report failure in run_feedback must also return non-zero (F-13)
    cfg_fb_sumfail = tmp_path / "fb_sumfail.yaml"
    cfg_fb_sumfail.write_text(yaml.safe_dump({
        "stage": "dedupe",
        "output_path": str(fb_out),
        "synthesis_datasets": [{"name": "ToMBench"}],
        "leakage_guard": {"test_root": str(test_root)},
    }), encoding="utf-8")
    monkeypatch.setattr(fb_report, "save_summary_report", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    assert run_feedback.run_pipeline(str(cfg_fb_sumfail)) == 1


# ============================================================================
# Round-2 Residual Verification Suite (R2-01..R2-09)
# ============================================================================


def test_round2_r2_01_to_r2_09_residuals(tmp_path, monkeypatch):
    from feedback.stage1_load_predictions import load_bad_cases_from_predictions
    from feedback.stage2_diagnosis import DimensionDiagnosisReport, run_stage2_dimension_diagnosis
    from feedback.stage3_synthesis import ToMBenchQuestionFlat, ToMBenchSynthesisOutput, run_stage3_synthesis
    from feedback.stage4_lsh_filter import run_stage4_lsh_filter
    from filter.eval.eval_answerability_full import run_answerability_on_df
    from filter.eval.eval_passk import _BUCKET_API_ERROR, run_passk_on_df
    from filter.eval.eval_shortcut import run_shortcut_on_df
    from filter.pipeline import (
        _is_iter_cache_compatible,
        assign_labels,
        run_filter_loop,
        run_finalize,
        run_single_iteration,
    )
    from src import runner
    from src.config import load_yaml_config
    from src.evaluation.choice_extraction import extract_choices
    from src.evaluation.judge import rule_judge_grouped, rule_judge_mcq
    from src.evaluation.open_judge import build_open_ctx
    from src.evaluation.paths import save_config
    from src.evaluation.prompts import build_option_bundle
    from src.evaluation.storage import save_metrics, write_prediction_file
    from src.evaluation.voting import vote_collapse
    from src.llm.agent_client import AgentClient
    from src.llm.client import LLMResponse
    from src.llm.llm_utils import extract_json
    from tasks.EmoBench.metrics import compute_metrics as emobench_metrics
    from tasks.EmoBench.prompt import prepare_samples as emobench_prepare

    # --- R2-01 (F-04): fenced & prose-prefixed root arrays / truncated arrays MUST return None ---
    assert extract_json('```json\n[{"score": 9}]\n```') is None
    assert extract_json('output: [{"score": 9}]') is None
    assert extract_json('Note: [{"score": 9}, {"score":') is None
    assert extract_json('```json\n{"score": 8, "reason": "ok"}\n```') == {"score": 8, "reason": "ok"}

    # --- R2-09 (F-01, F-02, F-17): v1 EmoBench freeze, v2 cross-line negation, dataset guard, EA/EU ID, force_mcq ---
    opts = {"A": "Alpha", "B": "Beta"}
    assert extract_choices("答案不是：\n\\boxed{A}", opts, multiple=False, scoring_version=2) is None
    assert extract_choices("No answer\n\\boxed{A}", opts, multiple=False, scoring_version=2) is None

    # Non-SoMBench carrying meta.qtype="Q1" must NOT be routed to strict SoMBench parser
    tb_with_qtype = {
        "dataset": "ToMBench",
        "sample_id": "tb-qt",
        "prompt_type": "mcq_single",
        "extractor": "cot",
        "scoring_version": 2,
        "options": {"A": "yes", "B": "no"},
        "correct_letters": ["A"],
        "meta": {"qtype": "Q1"},
        "pred": {"content": r"Therefore \boxed{\text{A}} is correct.", "reasoning": ""},
    }
    assert rule_judge_mcq(tb_with_qtype, scoring_version=2)["is_correct"] is True

    # v1 EmoBench grouped empty record does NOT change eu_subquestion denominator (07d5950 fidelity)
    emo_sub = [{"subtype": "emotion", "options": {"A": "x", "B": "y"}, "correct_letters": ["A"]}]
    emo_v1_recs = [
        {"sample_id": "e1", "prompt_type": "mcq_grouped", "meta": {"sub_questions": emo_sub}, "pred": {"content": r"\boxed{A}"}},
        {"sample_id": "e2", "prompt_type": "mcq_grouped", "meta": {"sub_questions": emo_sub}, "pred": {"content": ""}},
    ]
    emo_v1_res = [rule_judge_grouped(r, scoring_version=1) for r in emo_v1_recs]
    m_v1 = emobench_metrics(emo_v1_recs, emo_v1_res)
    assert m_v1["dimensions"]["eu_subquestion"]["emotion"] == {"acc": 1.0, "n": 1}
    emo_v2_recs = [dict(r, scoring_version=2) for r in emo_v1_recs]
    emo_v2_res = [rule_judge_grouped(r, scoring_version=2) for r in emo_v2_recs]
    m_v2 = emobench_metrics(emo_v2_recs, emo_v2_res)
    assert m_v2["dimensions"]["eu_subquestion"]["emotion"] == {"acc": 0.5, "n": 2}

    # EmoBench EU pair_id=0 appearing BEFORE EA sample_id="0" must produce unique IDs
    emo_mix = [
        {"sample_id": "eu-1", "story": "S1", "question": "E?", "answer": {"correct_answers": ["joy"], "wrong_answers": ["sad"]},
         "meta": {"subset": "EU", "paired_group_id": 0, "question_subtype": "emotion", "lang": "en"}},
        {"sample_id": "eu-2", "story": "S1", "question": "C?", "answer": {"correct_answers": ["gift"], "wrong_answers": ["rain"]},
         "meta": {"subset": "EU", "paired_group_id": 0, "question_subtype": "cause", "lang": "en"}},
        {"sample_id": "0", "story": "S2", "question": "EA?", "answer": {"correct_answers": ["act"], "wrong_answers": ["wait"]},
         "meta": {"subset": "EA", "lang": "en"}},
    ]
    emo_prepared = emobench_prepare(emo_mix)
    assert len({s["sample_id"] for s in emo_prepared}) == 2

    # force_mcq=True must still reject conflicting distractor leaving < 2 options
    with pytest.raises(ValueError):
        build_option_bundle("SoMBench", "q2-conflict", {"correct_answers": ["x"], "wrong_answers": ["x"]}, 0, force_mcq=True)

    # --- R2-06 (F-06) & R2-07 (F-14): load_yaml_config -> build_open_ctx("rubric") + X-API-Key/accessToken ---
    monkeypatch.setenv("R2_SECRET_KEY", "k$R2_LITERAL")
    monkeypatch.setenv("R2_LITERAL", "MANGLED")
    monkeypatch.setenv("R2_MODEL_VAR", "claude-opus-5-5")
    rubric_file = tmp_path / "rubric.json"
    rubric_file.write_text(json.dumps({"1.1": "Grade {story} {question} {prediction} {reference}"}), encoding="utf-8")
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text(
        yaml.safe_dump({
            "dataset": "SoMBench",
            "judge1": {
                "model_name": "${R2_MODEL_VAR}",
                "api_key": "${R2_SECRET_KEY}",
                "api_url": "https://judge.invalid/v1",
            },
            "rubric": {"prompts_file": "rubric.json", "key_field": "q4_dimension"},
        }),
        encoding="utf-8",
    )
    loaded_task = load_yaml_config(task_yaml)
    ctx_rub = build_open_ctx(loaded_task, "rubric", task_dir=tmp_path)
    assert ctx_rub.judge_clients[0].api_key == "k$R2_LITERAL"

    # AgentClient.from_config rejects unresolved env var
    monkeypatch.delenv("R2_UNSET_AGENT_KEY", raising=False)
    with pytest.raises(ValueError, match="api_key"):
        AgentClient.from_config(
            {"api_url": "http://127.0.0.1:8100"},
            {"api_url": "https://x/v1", "api_key": "$R2_UNSET_AGENT_KEY", "model_name": "m"},
        )

    # paths.py strips hyphenated and camelCase secret keys while keeping max_tokens
    cfg_dir = tmp_path / "cfg_strip"
    cfg_dir.mkdir()
    save_config(
        cfg_dir,
        dataset_config={
            "dataset": "ToMBench",
            "headers": {
                "X-API-Key": "s1",
                "X-Auth-Token": "s2",
                "Set-Cookie": "s3",
                "Proxy-Authorization": "s4",
                "X-Safe": "keep",
            },
            "accessToken": "s5",
            "max_tokens": 32768,
        },
        experiment_config={"maxTokens": 4096, "apiKey": "s6"},
    )
    saved = json.loads((cfg_dir / "config.json").read_text(encoding="utf-8"))
    assert saved["dataset_config"]["headers"] == {"X-Safe": "keep"}
    assert "accessToken" not in saved["dataset_config"]
    assert saved["dataset_config"]["max_tokens"] == 32768
    assert saved["experiment_config"] == {"maxTokens": 4096}

    # --- R2-02 (F-12) & R2-03 (F-11): Filter non-empty length truncation, meta.lang/model fp, finalize stale cleanup ---
    trunc_df = pd.DataFrame([
        {"story": "S0", "question": "Q0?", "answer": {"correct_answers": ["yes"], "wrong_answers": ["no"]}, "meta": {"id": "t0", "lang": "en"}},
    ])

    class _AlwaysTruncClient:
        model = "model-v1"

        def batch_generate(self, prompts, desc="", **kwargs):
            return [LLMResponse(content=r"\boxed{A}", reasoning="", finish_reason="length") for _ in prompts]

    pk_trunc = run_passk_on_df(trunc_df, "ToMBench", k=3, simple_client=_AlwaysTruncClient())
    assert pk_trunc.iloc[0]["bucket"] == _BUCKET_API_ERROR

    sc_trunc = run_shortcut_on_df(trunc_df, "ToMBench", k=3, simple_client=_AlwaysTruncClient(), judge_client=_AlwaysTruncClient())
    assert bool(sc_trunc.iloc[0]["shortcut_api_error"]) is True
    assert bool(sc_trunc.iloc[0]["is_shortcut"]) is False

    ans_trunc = run_answerability_on_df(trunc_df, "ToMBench", strong_client=_AlwaysTruncClient())
    assert bool(ans_trunc.iloc[0]["answerability_api_error"]) is True
    pk_part = pd.DataFrame({"sample_id": ["t0"], "__row_idx": [0], "pass_at_k": [1], "bucket": ["partial"]})
    ans_trunc["__row_idx"] = [0]
    lbl_ans_trunc = assign_labels(trunc_df, pk_part, ans_trunc, pd.DataFrame(), iter_n=1)
    assert lbl_ans_trunc.iloc[0]["label"] == "api_error"

    # Duplicate __row_idx=[0, 0] rejected by _is_iter_cache_compatible
    bad_cache_dir = tmp_path / "bad_idx_cache"
    bad_cache_dir.mkdir()
    (bad_cache_dir / "iter_meta.json").write_text(json.dumps({"fingerprint": "fp", "rows": 2}), encoding="utf-8")
    pd.DataFrame({"sample_id": ["a", "b"], "__row_idx": [0, 0], "pass_at_k": [1, 1], "bucket": ["partial", "partial"]}).to_parquet(
        bad_cache_dir / "passk.parquet", index=False
    )
    assert _is_iter_cache_compatible(bad_cache_dir, "fp", 2) is False

    # Changing meta.lang OR model name invalidates iter cache
    class _CountingClient:
        def __init__(self, model_name):
            self.model = model_name
            self.calls = 0

        def batch_generate(self, prompts, desc="", **kwargs):
            self.calls += 1
            if desc.startswith("answerability"):
                return [LLMResponse(content=json.dumps({"label": "answerable", "reason": "ok"}), reasoning="") for _ in prompts]
            return [LLMResponse(content=r"\boxed{Z}", reasoning="", finish_reason="stop") for _ in prompts]

    c1 = _CountingClient("m-v1")
    iter_dir = tmp_path / "fp_test_iter"
    df_en = pd.DataFrame([{"story": "S", "question": "Q", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "1", "lang": "en"}}])
    run_single_iteration("ToMBench", 1, df_en, iter_dir, {"simple": c1, "strong": c1, "judge": c1, "repair": c1}, repair_enabled=False, pass_k=1, shortcut_k=1)
    calls_1 = c1.calls
    # Change meta.lang -> must invalidate & recompute
    df_zh = pd.DataFrame([{"story": "S", "question": "Q", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "1", "lang": "zh"}}])
    run_single_iteration("ToMBench", 1, df_zh, iter_dir, {"simple": c1, "strong": c1, "judge": c1, "repair": c1}, repair_enabled=False, pass_k=1, shortcut_k=1)
    assert c1.calls > calls_1
    calls_2 = c1.calls
    # Change client model name -> must invalidate & recompute
    c2 = _CountingClient("m-v2")
    run_single_iteration("ToMBench", 1, df_zh, iter_dir, {"simple": c2, "strong": c2, "judge": c2, "repair": c2}, repair_enabled=False, pass_k=1, shortcut_k=1)
    assert c2.calls > 0

    # Stale tail eval_iter2/eval_iter3 & removed stale split_old must NOT leak into run_finalize
    fin_out = tmp_path / "fin_stale"
    split_file = tmp_path / "split_a.parquet"
    df_en.to_parquet(split_file, index=False)
    split_root = fin_out / "_intermediate" / "ToMBench" / "split_split_a"
    stale_iter2 = split_root / "eval_iter2"
    stale_iter3 = split_root / "eval_iter3"
    stale_iter2.mkdir(parents=True)
    stale_iter3.mkdir(parents=True)
    stale_row = pd.DataFrame([{"story": "STALE_FROM_RUN1", "question": "Q", "answer": {"correct_answers": ["a"], "wrong_answers": ["b"]}, "meta": {"id": "stale-1"}}])
    stale_row.to_parquet(stale_iter2 / "repaired.parquet", index=False)
    pd.DataFrame({"sample_id": ["stale-1"], "label": ["hard"]}).to_parquet(stale_iter3 / "labels.parquet", index=False)
    # Also plant a removed stale split_old
    stale_split = fin_out / "_intermediate" / "ToMBench" / "split_old" / "eval_iter1"
    stale_split.mkdir(parents=True)
    stale_row.to_parquet(stale_split.parent / "sampled_input.parquet", index=False)
    pd.DataFrame({"sample_id": ["stale-1"], "label": ["hard"]}).to_parquet(stale_split / "labels.parquet", index=False)

    f_cfg = {"output_root": str(fin_out), "pass_k": 1, "shortcut_k": 1, "repair_enabled": False}
    run_filter_loop("ToMBench", split_file, max_iter=1, config=f_cfg, clients={"simple": c2, "strong": c2, "judge": c2, "repair": c2})
    assert not stale_iter2.exists() and not stale_iter3.exists()
    (fin_out / "_intermediate" / "ToMBench" / "filter_summary.json").write_text(
        json.dumps({"dataset": "ToMBench", "split_summaries": [{"split": "split_a"}]}),
        encoding="utf-8",
    )
    final_pq = run_finalize("ToMBench", f_cfg)
    final_df = pd.read_parquet(final_pq)
    assert "STALE_FROM_RUN1" not in set(final_df["story"].tolist())

    # --- R2-04 (F-16): real byte-by-byte trickle (2xx & 500), separate retryable="false", full server validation ---
    retry_hits = {"n": 0}

    class _TrickleAndRetryHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            sid = req.get("sample_id")
            if sid == "retryable-false-ample":
                retry_hits["n"] += 1
                body = json.dumps({"sample_id": sid, "error": {"code": "UNKNOWN", "retryable": "false", "message": "x"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if sid in ("drip-200", "drip-500"):
                payload = (
                    json.dumps({"sample_id": sid, "prediction": "A"})
                    if sid == "drip-200"
                    else json.dumps({"sample_id": sid, "error": {"code": "INTERNAL", "retryable": False, "message": "slow"}})
                ).encode("utf-8")
                self.send_response(200 if sid == "drip-200" else 500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                for b in payload:
                    try:
                        self.wfile.write(bytes([b]))
                        self.wfile.flush()
                    except OSError:
                        return
                    time.sleep(0.04)

    srv_t = ThreadingHTTPServer(("127.0.0.1", 0), _TrickleAndRetryHandler)
    port_t = srv_t.server_address[1]
    th_t = threading.Thread(target=srv_t.serve_forever, daemon=True)
    th_t.start()
    try:
        # Separate ample-timeout client proves retryable="false" truly does not retry (not blocked by timeout!)
        cli_ample = AgentClient(
            base_url=f"http://127.0.0.1:{port_t}",
            timeout=5.0,
            per_sample_timeout=5.0,
            max_retries=2,
            model_credentials={"api_url": "https://x", "api_key": "k", "model_name": "m"},
        )
        res_rf = cli_ample.batch_generate(["p"], payloads=[{"sample_id": "retryable-false-ample", "prompt_type": "open"}])
        assert res_rf[0].content is None and retry_hits["n"] == 1

        # Real byte-by-byte trickle (1 byte / 40ms) MUST abort near 150ms (well under 0.6s) for BOTH 200 and 500!
        cli_tight = AgentClient(
            base_url=f"http://127.0.0.1:{port_t}",
            timeout=5.0,
            per_sample_timeout=0.15,
            max_retries=0,
            model_credentials={"api_url": "https://x", "api_key": "k", "model_name": "m"},
        )
        for sid in ("drip-200", "drip-500"):
            t0 = time.monotonic()
            out_d = cli_tight.batch_generate(["p"], payloads=[{"sample_id": sid, "prompt_type": "open"}])
            elapsed = time.monotonic() - t0
            assert out_d[0].content is None
            assert elapsed < 0.6, f"{sid} took {elapsed:.2f}s (exceeded deadline enforcement)"
    finally:
        srv_t.shutdown()
        srv_t.server_close()

    # agents/server.py full required schema validation
    sol_dir = tmp_path / "sol_strict"
    sol_dir.mkdir()
    (sol_dir / "solution.py").write_text("def predict(sample, model):\n    return 'A'\n", encoding="utf-8")
    monkeypatch.setenv("SOLUTION_DIR", str(sol_dir))
    monkeypatch.delitem(sys.modules, "solution", raising=False)
    spec = importlib.util.spec_from_file_location("test_agents_server_strict", REPO_ROOT / "agents" / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.delitem(sys.modules, "solution", raising=False)
    srv_s = mod.ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    port_s = srv_s.server_address[1]
    th_s = threading.Thread(target=srv_s.serve_forever, daemon=True)
    th_s.start()
    try:
        valid_base = {
            "sample_id": "ok",
            "prompt_type": "open",
            "lang": "en",
            "story": "S",
            "question": "Q?",
            "model": {"api_url": "https://x", "api_key": "k", "model_name": "m"},
        }
        for bad_payload in (
            {"sample_id": "s1"},  # missing prompt_type
            {**valid_base, "lang": "fr"},
            {**valid_base, "story": None},
            {**valid_base, "question": ""},
            {**valid_base, "model": {"api_url": "https://x"}},
            {**valid_base, "prompt_type": "mcq_grouped", "sub_questions": [{}]},
        ):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port_s}/predict",
                data=json.dumps(bad_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=3)
            assert exc.value.code == 400
    finally:
        srv_s.shutdown()
        srv_s.server_close()

    # --- R2-05 (F-13) & R2-08 (F-08..F-10): Feedback residuals ---
    # 1. Stage 1 del_tom truncated repeat with gold letter does NOT emit _wrong_answer == _gold_answer;
    #    story mismatch across models raises; missing prompt_type legacy raw_prediction works.
    exp_dt = tmp_path / "fb_res" / "ToMBench" / "mA" / "exp_1"
    exp_dt.mkdir(parents=True)
    dt_recs = [
        {
            "sample_id": "d1", "sample_index": 0, "repeat": 0, "story": "Story 1", "question": "Q?",
            "correct_answers": ["yes"], "wrong_answers": ["no"], "options": {"A": "yes", "B": "no"},
            "correct_letters": ["A"], "prompt": "P", "protocol": "del_tom", "prompt_type": "mcq_single",
            "scoring_version": 2, "meta": {"ability": "belief"},
            "pred": {"content": r"\boxed{A}", "reasoning": "", "finish_reason": "length"},
        },
        {
            "sample_id": "d1", "sample_index": 0, "repeat": 1, "story": "Story 1", "question": "Q?",
            "correct_answers": ["yes"], "wrong_answers": ["no"], "options": {"A": "yes", "B": "no"},
            "correct_letters": ["A"], "prompt": "P", "protocol": "del_tom", "prompt_type": "mcq_single",
            "scoring_version": 2, "meta": {"ability": "belief"},
            "pred": {"content": r"\boxed{B}", "reasoning": "", "finish_reason": "stop"},
        },
    ]
    write_prediction_file(exp_dt, dt_recs)
    _, voted_dt = vote_collapse(dt_recs, scoring_version=2)
    save_metrics(exp_dt, [{"accuracy": 0.0, "per_sample_results": voted_dt}])
    bc_out = load_bad_cases_from_predictions("ToMBench", str(tmp_path / "fb_res"), [{"name": "mA", "exp": None}], output_dir=str(tmp_path / "bc1"))
    bc_rows = [json.loads(line) for line in (bc_out / "bad_cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(bc_rows) == 1 and bc_rows[0]["_wrong_answer"] == "B" and bc_rows[0]["_wrong_answer"] != bc_rows[0]["_gold_answer"]

    # Story mismatch across models with identical sample_id & question raises ValueError
    exp_sm = tmp_path / "fb_res" / "ToMBench" / "mB" / "exp_1"
    exp_sm.mkdir(parents=True)
    write_prediction_file(exp_sm, [{**dt_recs[1], "story": "DIFFERENT STORY"}])
    with pytest.raises(ValueError, match="story"):
        load_bad_cases_from_predictions("ToMBench", str(tmp_path / "fb_res"), [{"name": "mA", "exp": None}, {"name": "mB", "exp": None}], output_dir=str(tmp_path / "bc_sm"))

    # Legacy raw_prediction without prompt_type works without KeyError
    exp_nopt = tmp_path / "fb_res" / "ToMBench" / "mNoPt" / "exp_1"
    exp_nopt.mkdir(parents=True)
    write_prediction_file(exp_nopt, [{
        "sample_id": "np1", "sample_index": 0, "repeat": 0, "story": "S", "question": "Q",
        "options": {"A": "x", "B": "y"}, "correct_letters": ["A"], "raw_prediction": r"\boxed{B}", "meta": {"ability": "b"},
    }])
    bc_nopt = load_bad_cases_from_predictions("ToMBench", str(tmp_path / "fb_res"), [{"name": "mNoPt", "exp": None}], output_dir=str(tmp_path / "bc_nopt"))
    assert len((bc_nopt / "bad_cases.jsonl").read_text(encoding="utf-8").splitlines()) == 1

    # 2. Stage 2 switching diagnosis model invalidates cache; Stage 3 empty reports deletes stale candidates; Room A.
    tb_room = ToMBenchQuestionFlat(
        story="She left Room A.",
        question="She was in Room A. Where now? A. Hall B. Desk C. Park D. Beach",
        correct_letter="A",
        meta_ability="false_belief",
        meta_id="rm1",
    ).to_storage_dict()
    assert tb_room["question"] == "She was in Room A. Where now?"
    assert tb_room["answer"]["correct_answers"] == ["Hall"]
    assert tb_room["answer"]["wrong_answers"] == ["Desk", "Park", "Beach"]

    s2_calls = [0]
    class _S2Fake:
        def batch_generate_structure(self, prompts, schema, **kwargs):
            s2_calls[0] += 1
            return [LLMResponse(content=DimensionDiagnosisReport(
                dimension="belief", common_error_patterns=[f"p{s2_calls[0]}"],
                primary_cognitive_operation="belief_state_update", recommended_synthesis_themes=["t"],
                difficulty_distribution={"hard": 1.0},
            ), reasoning="") for _ in prompts]

    monkeypatch.setattr(runner, "create_llm_client", lambda cfg: _S2Fake())
    d_root = tmp_path / "s2_model_switch"
    rep_dir = run_stage2_dimension_diagnosis(str(bc_out), "ToMBench", {"model_name": "diag-A"}, total_reports=1, bad_cases_per_report=1, output_dir=str(d_root))
    assert s2_calls[0] == 1
    run_stage2_dimension_diagnosis(str(bc_out), "ToMBench", {"model_name": "diag-B"}, total_reports=1, bad_cases_per_report=1, output_dir=str(d_root))
    assert s2_calls[0] == 2

    # Empty dimension_reports.jsonl deletes stale candidates_*.jsonl
    s3_out_dir = tmp_path / "s3_empty"
    stale_cand = s3_out_dir / "ToMBench" / "candidates_m1.jsonl"
    stale_cand.parent.mkdir(parents=True)
    stale_cand.write_text('{"stale": true}\n', encoding="utf-8")
    (rep_dir / "dimension_reports.jsonl").write_text("", encoding="utf-8")
    assert run_stage3_synthesis(str(rep_dir), "ToMBench", {}, samples_per_report=1, output_dir=str(s3_out_dir), model_name="m1") is None
    assert not stale_cand.exists()

    # 3. Stage 4 string "false" does NOT bypass empty test index guard
    with pytest.raises(RuntimeError, match="empty"):
        run_stage4_lsh_filter(
            {"leakage_guard": {"test_root": str(tmp_path / "empty_tests"), "allow_empty_test_index": "false"}},
            [{"name": "ToMBench"}],
            tmp_path / "s4_out",
        )

    # 4. run_feedback Stage 1 with models=[] returns non-zero (1)
    import run_feedback
    fb_empty_models = tmp_path / "fb_empty_models.yaml"
    fb_empty_models.write_text(yaml.safe_dump({
        "stage": "load",
        "output_path": str(tmp_path / "fb_em_out"),
        "synthesis_datasets": [{"name": "ToMBench", "models": []}],
    }), encoding="utf-8")
    assert run_feedback.run_pipeline(str(fb_empty_models)) == 1


def test_real_data_audit_fixes_prev_line_and_bare_letter_fallback():
    """Regression tests for the 2 over-rejection issues discovered in 782k real-data replay."""
    from src.evaluation.choice_extraction import extract_choices
    from src.evaluation.judge import rule_judge_mcq

    som_opts = {"A": "选项A", "B": "选项B", "C": "选项C", "D": "选项D", "E": "选项E"}

    # 1. SoMBench v2: narrative analysis paragraphs mentioning story characters "无法回答"/"拒绝回答"
    #    or concluding option-E elimination with "→ 不是" before a standalone \boxed{} MUST NOT be rejected.
    story_refusal_cases = [
        ("文本通过她的内心独白和无法回答林指导的问题，揭示了她真实的心理状态是**混合的、模糊的**。\n\n\\boxed{D}", False, "D"),
        ("4. 因此，这两处线索并不一致表明陈工在故意对抗、拒绝回答。该陈述为“否”。\n\n\\boxed{B}", False, "B"),
        ("4. 故事本身就支持兼顾。林知远的追问（⑫）是点到为止的引导，并没有表态拒绝回答战术问题。\n\n\\boxed{B}", False, "B"),
        ("（注意区分：A\"无法确定\"是指连\"能否判定\"这个问题本身都无法回答；因此陈述为假，应选\"否\"。）\n\n\\boxed{B}", False, "B"),
        ("因记忆衰退而无法回答。文本明确交代：她事实上从未收吴启明为徒，不能认定为纯粹无意的记忆失误。\n\n\\boxed{A}", False, "A"),
        ("**E｜小满和Ray私下问\"是否找下家\"** — 把它定性为破裂开始是把症状误认为触发点。→ 不是\n\n\\boxed{A,C,D}", True, ["A", "C", "D"]),
    ]
    for text, multiple, expected in story_refusal_cases:
        assert extract_choices(text, som_opts, multiple=multiple, scoring_version=2) == expected

    # Genuine standalone cross-line negation/refusal lead-ins MUST STILL be rejected.
    for neg_text in (
        "答案不是：\n\\boxed{A}",
        "排除：\n\\boxed{A}",
        "不选：\n\\boxed{A}",
        "No answer\n\\boxed{A}",
        "无法回答。\n\\boxed{A}",
        "I cannot answer.\n\\boxed{A}",
        "Not:\n\\boxed{A}",
    ):
        assert extract_choices(neg_text, som_opts, multiple=False, scoring_version=2) is None

    # 2. Non-SoMBench v2: bare valid option letter(s) with zero surrounding prose (e.g., thinking models
    #    emitting "D" / "**E**" in content after reasoning_content) MUST be accepted when in options.
    hitom_opts = {ch: f"loc_{ch}" for ch in "ABCDEFGHIJKLMNO"}
    for content, expected in (
        ("D", "D"),
        ("**E**", "E"),
        ("(H)", "H"),
        ("`M`", "M"),
        ("$C$", "C"),
        ("A.", "A"),
        ("<think>long chain of thought</think>\nB", "B"),
    ):
        rec = {
            "dataset": "HiToM",
            "sample_id": "h-bare",
            "prompt_type": "mcq_single",
            "extractor": "cot",
            "scoring_version": 2,
            "options": hitom_opts,
            "correct_letters": [expected],
            "pred": {"content": content, "reasoning": "cot in reasoning_content", "finish_reason": "stop"},
            "meta": {},
        }
        res = rule_judge_mcq(rec, scoring_version=2)
        assert res["is_correct"] is True and res["extracted"] == expected

    # Bare multi-choice valid letters accepted; compact words / OOR / prose / truncated MUST STILL fail!
    multi_rec = {
        "dataset": "FanToM",
        "sample_id": "f-multi-bare",
        "prompt_type": "mcq_multi",
        "extractor": "cot",
        "scoring_version": 2,
        "options": {"A": "Alice", "B": "Bob", "C": "Carol"},
        "correct_letters": ["A", "C"],
        "pred": {"content": "**A, C**", "reasoning": "", "finish_reason": "stop"},
        "meta": {},
    }
    assert rule_judge_mcq(multi_rec, scoring_version=2)["is_correct"] is True

    for bad_content, ptype in (
        ("Z", "mcq_single"),  # out of range for HiToM A-O
        ("BAD", "mcq_multi"),  # compact 3-letter word
        ("AB", "mcq_multi"),  # compact unboxed 2-letter token
        ("A, B", "mcq_single"),  # multiple letters for mcq_single
        ("Step 1... checking line19", "mcq_single"),  # truncated prose ending in 'e'
        ("Charlotte saw the potato, so Charlotte", "mcq_single"),  # truncated prose ending in 'e'
        ("Reasoning line\nD", "mcq_single"),  # multiline unboxed prose
        (r"draft \boxed{X} truncated", "mcq_single"),  # OOR prompt-echo box
    ):
        bad_rec = {
            "dataset": "HiToM",
            "sample_id": "h-bad",
            "prompt_type": ptype,
            "extractor": "cot",
            "scoring_version": 2,
            "options": hitom_opts,
            "correct_letters": ["E"],
            "pred": {"content": bad_content, "reasoning": "", "finish_reason": "stop"},
            "meta": {},
        }
        res = rule_judge_mcq(bad_rec, scoring_version=2)
        assert res["is_correct"] is False and res["error_reason"] == "extraction_failed"

    # finish_reason=="length" on bare letter MUST STILL report truncated
    trunc_bare = {
        "dataset": "HiToM",
        "sample_id": "h-trunc",
        "prompt_type": "mcq_single",
        "extractor": "cot",
        "scoring_version": 2,
        "options": hitom_opts,
        "correct_letters": ["D"],
        "pred": {"content": "D", "reasoning": "", "finish_reason": "length"},
        "meta": {},
    }
    res_tb = rule_judge_mcq(trunc_bare, scoring_version=2)
    assert res_tb["is_correct"] is False and res_tb["error_reason"] == "truncated"

