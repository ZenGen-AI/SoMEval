"""Exercise the public prediction path, including persisted records and grading."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.evaluation.judge import rule_judge_mcq
from src.evaluation.open_judge import OpenJudgeContext, _build_rubric_prompt, judge_open
from src.evaluation.prediction import predict_records
from src.evaluation.storage import read_prediction_file, write_prediction_file


def sample(kind, question, correct, wrong):
    return dict(sample_id="sample", story="故事中提到 2 字内。", question=question,
                answer=dict(correct_answers=correct, wrong_answers=wrong),
                meta=dict(qtype=kind, lang="zh"))


class Recorder:
    def batch_generate(self, prompts, **kwargs):
        self.kwargs = kwargs
        return [SimpleNamespace(content="甲 \n乙尾", reasoning="") for _ in prompts]


def predict(row, protocol="cot", **kwargs):
    client = Recorder()
    original = deepcopy(row)
    record, = predict_records([row], "SoMBench", client, 1, protocol=protocol, **kwargs)
    assert row == original
    return record, client.kwargs


@pytest.mark.parametrize("protocol", ["cot", "direct", "direct_think", "del_tom", None])
def test_q2_key_size_does_not_control_instructions_or_grading(protocol):
    # The same option order before shuffling, with two different answer keys.
    first = sample("Q2", "选出符合项（多选）", ["甲"], ["乙", "丙"])
    second = sample("Q2", first["question"], ["甲", "乙"], ["丙"])
    a, call_a = predict(first, protocol)
    b, call_b = predict(second, protocol)
    assert a["prompt_type"] == b["prompt_type"] == "mcq_multi"
    assert a["options"] == b["options"] and len(a["options"]) == 3
    assert a["prompt"] == b["prompt"] and call_a == call_b
    assert "多选" not in a["prompt"]
    instruction = call_a["system_prompts"][0] if protocol else a["prompt"]
    assert "一个或多个答案" in instruction

    def score(row, letters):
        row["pred"]["content"] = r"\boxed{" + ",".join(letters) + "}"
        return rule_judge_mcq(row)["is_correct"]

    for row in [a, b]:
        assert score(row, row["correct_letters"])
        assert not score(row, row["correct_letters"] + row["wrong_letters"])
    assert not score(b, b["correct_letters"][:1])


def test_q2_agent_receives_options_and_no_answer_count():
    row = sample("Q2", "问题（可多选）", ["甲"], ["乙"])
    record, call = predict(row, protocol=None, agent_mode=True)
    payload, = call["payloads"]
    assert payload["options"] == record["options"]
    assert payload["prompt_type"] == "mcq_multi"
    assert not {"answer", "correct_letters", "wrong_letters"} & payload.keys()


@pytest.mark.parametrize("question,limit", [
    ("最多不超过 300 个字符", 300), ("请回答（400字以内）", 400),
    ("用350字内回答", 350), ("最多250字", 250), ("简述理由", 2000), ("0字内", 2000),
    ("分两部分，分别限100字和限200字", 2000), ("3000字内", 2000),
])
def test_q4_limit_from_question_only(question, limit):
    row, _ = predict(sample("Q4", question, ["参考"], []))
    assert row["meta"]["rubric_answer_max_chars"] == limit
    assert question in row["prompt"]
    assert f"最多不超过 {limit} 个字符" in row["prompt"]
    assert f"超过 {limit} 个字符的内容" in row["prompt"]


def test_q4_both_judges_get_same_prefix_without_mutating_saved_output(tmp_path):
    row, call = predict(sample("Q4", "请回答（4字内）", ["参考"], []))
    assert "最后一行" not in call["system_prompts"][0]
    assert "只输出答案文本" in row["prompt"]
    saved, = read_prediction_file(write_prediction_file(tmp_path, [row]))
    seen = []

    class Judge:
        def batch_generate_structure(self, prompts, schema, **kwargs):
            seen.extend(prompts)
            return [SimpleNamespace(content=schema(score=8))]

    ctx = OpenJudgeContext(mode="rubric", judge_clients=[Judge(), Judge()])
    judge_open([saved], ctx)
    assert len(seen) == 2 and seen[0] == seen[1]
    assert "【被测答案】\n甲 \n乙\n\n" in seen[0]
    assert saved["story"] in seen[0] and saved["question"] in seen[0] and "参考" in seen[0]
    assert saved["pred"]["content"] == "甲 \n乙尾"


def test_historical_record_keeps_default_rubric_cap():
    row = dict(question="100字内", meta={"qtype": "Q4"}, pred={"content": "甲" * 2000 + "尾"})
    prompt = _build_rubric_prompt(row, {})
    assert "甲" * 2000 in prompt and "尾" not in prompt


@pytest.mark.parametrize("kind", ["Q1", "Q3"])
def test_other_choice_types_are_unchanged(kind):
    from src.evaluation.protocols import system_prompt_for

    row, call = predict(sample(kind, "题干（单选）", ["甲"], ["乙"]))
    assert row["prompt_type"] == "mcq_single"
    assert row["question"] == "题干（单选）"
    assert call["system_prompts"] == [system_prompt_for("cot", "zh", "mcq_single")]
