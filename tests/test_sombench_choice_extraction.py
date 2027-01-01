"""Regression tests for option-aware parsing, grading and majority voting."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.evaluation.choice_extraction import extract_choices
from src.evaluation.judge import rule_judge_mcq
from src.evaluation.prediction import predict_records
from src.evaluation.voting import vote_collapse


OPTIONS = {"A": "否", "B": "无法确定", "C": "是"}
MANY = {k: "选项" + k for k in "ABCDE"}


@pytest.mark.parametrize("text", [
    "<boxed>A</boxed>", r"\boxed{\text{A}}", r"\(\boxed{\mathrm{A}}\)",
    "分析过程\n最终答案：Ａ。", r"\box{a}", r"\boxed{A}", "A", "\\boxed{\nA\n}",
])
def test_single(text):
    assert extract_choices(text, OPTIONS, multiple=False) == "A"


@pytest.mark.parametrize("text", [
    r"\boxed{\text{E、A}}", "<boxed>A,E</boxed>", r"\boxed{EA}", "答案：Ｅ，Ａ",
    r"\boxed{A}、\boxed{E}", "a, e, a", "<boxed>A,\nE</boxed>",
])
def test_choose_all(text):
    assert extract_choices(text, MANY, multiple=True) == ["A", "E"]


@pytest.mark.parametrize("text", [
    "I cannot answer", "BAD", "我排除 B", "答案是 A 或 B", r"\boxed{D}", r"\boxed{A,B}",
    r"\boxed{A} 或 \boxed{B}", r"\boxed{A} 是", "A\n<boxed>C</boxed>", r"\boxed{A",
    "A\nI decline.", "<boxed>A</boxed> or B", r"\boxed{A} \boxed{C}",
])
def test_invalid_or_ambiguous_answer_is_not_a_guess(text):
    assert extract_choices(text, OPTIONS, multiple=False, allow_text=True) is None


def test_option_text_requires_unique_mapping():
    assert extract_choices("是", OPTIONS, multiple=False, allow_text=True) == "C"
    assert extract_choices("是", {"A": "是", "B": "是"}, multiple=False, allow_text=True) is None
    assert extract_choices("是", OPTIONS, multiple=False) is None
    assert extract_choices(r"\boxed{A,Z}", MANY, multiple=True) is None


def predict(dataset, protocol, kind="Q3"):
    class Recorder:
        def batch_generate(self, prompts, **kwargs):
            return [SimpleNamespace(content="<boxed>A</boxed>", reasoning="") for _ in prompts]

    row = dict(sample_id="id", story="s", question="q", meta=dict(lang="zh", qtype=kind),
               answer=dict(correct_answers=["a"], wrong_answers=["b", "c"]))
    record, = predict_records([row], dataset, Recorder(), 1, protocol=protocol)
    return record


@pytest.mark.parametrize("protocol", ["direct", "direct_think", "cot", "del_tom"])
def test_scoring_and_voting_use_stored_policy(protocol):
    row = predict("SoMBench", protocol)
    original = deepcopy(row)
    assert row["extractor"] == "option_aware"
    score = rule_judge_mcq(row)
    assert score["extracted"] == "A"
    assert score["is_correct"] == ("A" in row["correct_letters"])
    _, results = vote_collapse([row, dict(row, repeat=1)])
    assert results[0]["extracted"] == "A"
    assert original == row


def test_no_change_to_other_tasks_or_legacy_files():
    assert predict("OtherDataset", "cot")["extractor"] == "cot"
    assert predict("SoMBench", None)["extractor"] == "legacy"
    archived = predict("SoMBench", "cot")
    archived.update(extractor="cot", pred={"content": r"\boxed{B}"})
    assert rule_judge_mcq(archived)["extracted"] == "B"


def test_set_grading_and_voting_reject_extra_or_invalid_letters():
    row = dict(sample_id="q", repeat=0, prompt_type="mcq_multi", extractor="option_aware",
               options=MANY, correct_letters=["A"], pred={"content": r"\boxed{\text{A,E}}"})
    assert rule_judge_mcq(row)["is_correct"] is False
    assert vote_collapse([row])[1][0]["extracted"] == ["A", "E"]
    row["pred"]["content"] = "I decline."
    assert rule_judge_mcq(row)["error_reason"] == "extraction_failed"
