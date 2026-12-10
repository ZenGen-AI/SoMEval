"""Unit tests for versioned Q4 open-ended rubric judging (v2 default vs v1 legacy)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import runner
from src.evaluation.data import load_task_config
from src.evaluation.open_judge import (
    DEFAULT_RUBRIC_JUDGE_VERSION,
    RUBRIC_JUDGE_PRESETS,
    OpenJudgeContext,
    RubricResult,
    _build_rubric_prompt,
    build_open_ctx,
    get_rubric_judge_preset,
    judge_open,
    resolve_rubric_judge_config,
)
from src.evaluation.paths import save_config
from src.evaluation.pipeline import run_metric_stage
from src.evaluation.storage import write_prediction_file
from src.llm.client import LLMResponse
from src.llm.llm_utils import build_extra_body, extract_json
from src.llm.structure_client import StructureClient


class _FakeJudgeClient:
    """Deterministic in-memory judge stub returning preconfigured scores per call."""

    def __init__(self, model_name: str, scores: List[int | None]):
        self.model = model_name
        self._scores = scores
        self.seen_prompts: List[str] = []

    def batch_generate_structure(self, prompts, response_object, mode="create", desc="Judging"):
        assert response_object is RubricResult
        assert mode == "create"
        self.seen_prompts.extend(prompts)
        responses = []
        for idx, _prompt in enumerate(prompts):
            score = self._scores[idx]
            if score is None:
                responses.append(LLMResponse(content=None, reasoning=""))
            else:
                responses.append(
                    LLMResponse(
                        content=RubricResult(score=score, reason=f"{self.model}:{score}"),
                        reasoning="",
                    )
                )
        return responses


def _sample_q4_record(sample_id: str, story: str = "小明以为钥匙在桌上，但小红已经把钥匙放进抽屉。") -> Dict[str, Any]:
    return {
        "sample_id": sample_id,
        "sample_index": 0,
        "repeat": 0,
        "prompt_type": "open",
        "story": story,
        "question": "小明会去哪里找钥匙？为什么？",
        "correct_answers": ["小明会去桌上找钥匙，因为他不知道小红移动了钥匙。"],
        "wrong_answers": [],
        "pred": {"content": "小明会去桌上找，因为他没有看到小红放进抽屉。", "reasoning": ""},
        "meta": {"dim": "1.1.1", "dim1": "Belief", "dim2": "1.1", "qtype": "Q4", "perspective": "third", "variant": "base", "length_mode": "short"},
    }


def _clear_judge_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "SOMBENCH_JUDGE_API_KEY",
        "SOMBENCH_JUDGE_API_URL",
        "SOMBENCH_JUDGE_BASE_URL",
        "SOMBENCH_JUDGE1_API_KEY",
        "SOMBENCH_JUDGE1_API_URL",
        "SOMBENCH_JUDGE1_BASE_URL",
        "SOMBENCH_JUDGE2_API_KEY",
        "SOMBENCH_JUDGE2_API_URL",
        "SOMBENCH_JUDGE2_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)


# --------------------------------------------------------------------------- #
# 1. Preset resolution: v2 default vs v1 legacy                               #
# --------------------------------------------------------------------------- #
def test_v2_is_default_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")

    assert DEFAULT_RUBRIC_JUDGE_VERSION == "v2"

    preset = get_rubric_judge_preset()
    assert preset["version"] == "v2"
    assert preset["threshold"] == 7.5
    assert [j["model_name"] for j in preset["judges"]] == [
        "claude-opus-5-5",
        "deepseek-v4.1-flash",
    ]

    # Minimal rubric config without judge_version / open_threshold / judge1 defaults to v2.
    spec = resolve_rubric_judge_config({"dataset": "SoMBench", "open_judge": "rubric"})
    assert spec["judge_version"] == "v2"
    assert spec["pass_threshold"] == 7.5
    assert spec["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash"]


def test_v1_legacy_preset_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("SOMBENCH_JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("SOMBENCH_JUDGE_API_URL", "https://example.invalid/v1")

    preset = get_rubric_judge_preset("v1")
    assert preset["version"] == "v1"
    assert preset["threshold"] == 7.0
    assert [j["model_name"] for j in preset["judges"]] == [
        "gpt-6-astra",
        "claude-opus-5-5",
    ]

    spec = resolve_rubric_judge_config(
        {"dataset": "SoMBench", "open_judge": "rubric", "judge_version": "v1"}
    )
    assert spec["judge_version"] == "v1"
    assert spec["pass_threshold"] == 7.0
    assert spec["judge_models"] == ["gpt-6-astra", "claude-opus-5-5"]


def test_sombench_config_yaml_defaults_to_v2_and_switches_to_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("SOMBENCH_JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("SOMBENCH_JUDGE_API_URL", "https://example.invalid/v1")

    task_cfg = load_task_config(str(REPO_ROOT / "tasks" / "SoMBench" / "config.yaml"))

    spec_v2 = resolve_rubric_judge_config(task_cfg)
    assert spec_v2["judge_version"] == "v2"
    assert spec_v2["pass_threshold"] == 7.5
    assert spec_v2["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash"]

    # Explicit CLI / experiment_config judge_version="v1" cleanly switches both models and threshold.
    spec_v1 = resolve_rubric_judge_config(task_cfg, judge_version="v1")
    assert spec_v1["judge_version"] == "v1"
    assert spec_v1["pass_threshold"] == 7.0
    assert spec_v1["judge_models"] == ["gpt-6-astra", "claude-opus-5-5"]


def test_unknown_judge_version_raises() -> None:
    with pytest.raises(ValueError, match="Unknown rubric judge_version"):
        get_rubric_judge_preset("v99")


# --------------------------------------------------------------------------- #
# 2. deepseek-v4.1-flash reasoning-token & timeout safeguards                 #
# --------------------------------------------------------------------------- #
def test_deepseek_v41_flash_token_and_timeout_safeguards(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("SOMBENCH_JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("SOMBENCH_JUDGE_API_URL", "https://example.invalid/v1")

    # Default v2 preset gives deepseek-v4.1-flash >= 20000 max_tokens and >= 420s timeout.
    spec = resolve_rubric_judge_config({"dataset": "SoMBench", "open_judge": "rubric"})
    ds_cfg = spec["judges"][1]
    assert ds_cfg["model_name"] == "deepseek-v4.1-flash"
    assert ds_cfg["max_tokens"] >= 20000
    assert ds_cfg["timeout"] >= 420.0
    assert ds_cfg["enable_thinking"] is True
    assert ds_cfg["top_k"] is None
    assert ds_cfg["presence_penalty"] is None

    # Shared low max_tokens/timeout must not truncate deepseek-v4.1-flash.
    spec_shared = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judge": {"max_tokens": 2048, "timeout": 60, "max_workers": 4},
        }
    )
    ds_shared = spec_shared["judges"][1]
    assert ds_shared["max_tokens"] >= 20000
    assert ds_shared["timeout"] >= 420.0
    assert ds_shared["max_workers"] == 4

    # Manual deepseek-v4.1-flash config without max_tokens/timeout gets safe defaults too.
    spec_manual = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judge1": {
                "model_name": "deepseek-v4.1-flash",
                "api_key": "k",
                "api_url": "https://example.invalid/v1",
            },
        }
    )
    assert spec_manual["judges"][0]["max_tokens"] >= 20000
    assert spec_manual["judges"][0]["timeout"] >= 420.0
    assert spec_manual["judges"][0]["enable_thinking"] is True


def test_structure_client_respects_timeout_and_optional_params() -> None:
    cfg = dict(RUBRIC_JUDGE_PRESETS["v2"]["judges"][1])
    cfg["api_key"] = "test-key"
    cfg["base_url"] = "https://example.invalid/v1"  # verify base_url alias too

    client = StructureClient.from_config(cfg)
    assert client.model == "deepseek-v4.1-flash"
    assert client.api_url == "https://example.invalid/v1"
    assert client.max_tokens >= 20000
    assert client.timeout >= 420.0
    assert client.top_k is None
    assert client.presence_penalty is None

    extra = build_extra_body(client.top_k, client.enable_thinking)
    assert extra == {}

    kwargs = client._build_request_kwargs([{"role": "user", "content": "hi"}], extra)
    assert kwargs["max_tokens"] >= 20000
    assert kwargs["timeout"] >= 420.0
    assert "extra_body" not in kwargs
    assert "presence_penalty" not in kwargs

    # Verify outer-brace JSON extraction fallback when reason contains braces.
    extracted = extract_json('{"score": 8, "reason": "提到了关键点{A}并给出证据"}')
    assert extracted == {"score": 8, "reason": "提到了关键点{A}并给出证据"}


# --------------------------------------------------------------------------- #
# 3. Boundary cases: v1 (>= 7.0) vs v2 (>= 7.5)                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("s1", "s2", "expected_avg", "expected_v1_pass", "expected_v2_pass"),
    [
        (6, 7, 6.5, False, False),
        (7, 7, 7.0, True, False),
        (6, 8, 7.0, True, False),
        (7, 8, 7.5, True, True),
        (8, 8, 8.0, True, True),
    ],
)
def test_threshold_boundary_cases_v1_vs_v2(
    s1: int,
    s2: int,
    expected_avg: float,
    expected_v1_pass: bool,
    expected_v2_pass: bool,
) -> None:
    records = [_sample_q4_record("q4_boundary")]
    rubric = {"prompts": {"1.1.1": {"prompt": "评分细则"}}, "key_field": "dim", "max_score": 10, "fallback": ""}

    ctx_v1 = OpenJudgeContext(
        mode="rubric",
        judge_clients=[
            _FakeJudgeClient("gpt-6-astra", [s1]),
            _FakeJudgeClient("claude-opus-5-5", [s2]),
        ],
        threshold=7.0,
        rubric=rubric,
        judge_version="v1",
        judge_models=["gpt-6-astra", "claude-opus-5-5"],
    )
    res_v1 = judge_open(records, ctx_v1)[0]
    assert res_v1["judge_score"] == pytest.approx(expected_avg)
    assert res_v1["judge1_score"] == float(s1)
    assert res_v1["judge2_score"] == float(s2)
    assert res_v1["is_correct"] is expected_v1_pass
    assert res_v1["error_reason"] == (None if expected_v1_pass else "below_threshold")
    assert res_v1["judge_version"] == "v1"
    assert res_v1["judge_models"] == ["gpt-6-astra", "claude-opus-5-5"]
    assert res_v1["pass_threshold"] == 7.0

    ctx_v2 = OpenJudgeContext(
        mode="rubric",
        judge_clients=[
            _FakeJudgeClient("claude-opus-5-5", [s1]),
            _FakeJudgeClient("deepseek-v4.1-flash", [s2]),
        ],
        threshold=7.5,
        rubric=rubric,
        judge_version="v2",
        judge_models=["claude-opus-5-5", "deepseek-v4.1-flash"],
    )
    res_v2 = judge_open(records, ctx_v2)[0]
    assert res_v2["judge_score"] == pytest.approx(expected_avg)
    assert res_v2["judge1_score"] == float(s1)
    assert res_v2["judge2_score"] == float(s2)
    assert res_v2["is_correct"] is expected_v2_pass
    assert res_v2["error_reason"] == (None if expected_v2_pass else "below_threshold")
    assert res_v2["judge_version"] == "v2"
    assert res_v2["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash"]
    assert res_v2["pass_threshold"] == 7.5


def test_rubric_judge_error_when_all_judges_fail() -> None:
    records = [_sample_q4_record("q4_err")]
    rubric = {"prompts": {}, "key_field": "dim", "max_score": 10, "fallback": "fallback"}
    ctx = OpenJudgeContext(
        mode="rubric",
        judge_clients=[
            _FakeJudgeClient("claude-opus-5-5", [None]),
            _FakeJudgeClient("deepseek-v4.1-flash", [None]),
        ],
        threshold=7.5,
        rubric=rubric,
        judge_version="v2",
        judge_models=["claude-opus-5-5", "deepseek-v4.1-flash"],
    )
    res = judge_open(records, ctx)[0]
    assert res["judge_score"] is None
    assert res["is_correct"] is False
    assert res["error_reason"] == "judge_error"
    assert res["judge_version"] == "v2"
    assert res["pass_threshold"] == 7.5


def test_story_context_included_in_rubric_prompt() -> None:
    record = _sample_q4_record("q4_story", story="这是一段关键的背景故事。")
    rubric = {"prompts": {"1.1.1": {"prompt": "维度细则"}}, "key_field": "dim", "max_score": 10, "fallback": ""}
    prompt = _build_rubric_prompt(record, rubric)
    assert "【故事背景】\n这是一段关键的背景故事。" in prompt
    assert "【问题】" in prompt


# --------------------------------------------------------------------------- #
# 4. Manual overrides & per-judge credential resolution                       #
# --------------------------------------------------------------------------- #
def test_manual_threshold_and_judge_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.invalid/v1")

    # Threshold-only manual override keeps v2 models.
    spec_thr = resolve_rubric_judge_config(
        {"dataset": "SoMBench", "open_judge": "rubric", "open_threshold": 8.0}
    )
    assert spec_thr["judge_version"] == "v2"
    assert spec_thr["pass_threshold"] == 8.0
    assert spec_thr["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash"]

    # Explicit single-judge legacy config must NOT append a second preset judge.
    spec_single = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "open_threshold": 7.0,
            "judge1": {
                "model_name": "custom-judge-1",
                "api_key": "k1",
                "api_url": "https://j1.invalid/v1",
                "enable_thinking": False,
                "max_tokens": 2048,
            },
        }
    )
    assert spec_single["judge_models"] == ["custom-judge-1"]
    assert spec_single["pass_threshold"] == 7.0
    assert spec_single["judges"][0]["max_tokens"] == 2048
    assert spec_single["judges"][0]["enable_thinking"] is False

    # Explicit two-judge manual override.
    spec_two = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judge1": {"model_name": "custom-a", "api_key": "ka", "base_url": "https://a.invalid/v1"},
            "judge2": {"model_name": "custom-b", "api_key": "kb", "api_url": "https://b.invalid/v1"},
        }
    )
    assert spec_two["judge_models"] == ["custom-a", "custom-b"]
    assert spec_two["judges"][0]["api_url"] == "https://a.invalid/v1"
    assert spec_two["judges"][1]["api_url"] == "https://b.invalid/v1"

    # Explicit judges list override.
    spec_list = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judges": ["model-x", {"model_name": "model-y", "max_tokens": 4096}],
        }
    )
    assert spec_list["judge_models"] == ["model-x", "model-y"]
    assert spec_list["judges"][0]["api_key"] == "openai-key"
    assert spec_list["judges"][1]["max_tokens"] == 4096


def test_per_judge_env_and_slot_credential_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("SOMBENCH_JUDGE1_API_KEY", "key-slot-1")
    monkeypatch.setenv("SOMBENCH_JUDGE1_API_URL", "https://slot1.invalid/v1")
    monkeypatch.setenv("SOMBENCH_JUDGE2_API_KEY", "key-slot-2")
    monkeypatch.setenv("SOMBENCH_JUDGE2_API_URL", "https://slot2.invalid/v1")

    task_cfg = load_task_config(str(REPO_ROOT / "tasks" / "SoMBench" / "config.yaml"))
    spec = resolve_rubric_judge_config(task_cfg)
    assert spec["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash"]
    assert spec["judges"][0]["api_key"] == "key-slot-1"
    assert spec["judges"][0]["api_url"] == "https://slot1.invalid/v1"
    assert spec["judges"][1]["api_key"] == "key-slot-2"
    assert spec["judges"][1]["api_url"] == "https://slot2.invalid/v1"

    # judge1/judge2 without model_name customize credentials while preserving preset models.
    spec_slot_cfg = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judge_version": "v2",
            "judge1": {"api_key": "inline-k1", "base_url": "https://inline1.invalid/v1"},
            "judge2": {"api_key": "inline-k2", "api_url": "https://inline2.invalid/v1"},
        }
    )
    assert spec_slot_cfg["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash"]
    assert spec_slot_cfg["judges"][0]["api_key"] == "inline-k1"
    assert spec_slot_cfg["judges"][0]["api_url"] == "https://inline1.invalid/v1"
    assert spec_slot_cfg["judges"][1]["api_key"] == "inline-k2"
    assert spec_slot_cfg["judges"][1]["api_url"] == "https://inline2.invalid/v1"
    assert spec_slot_cfg["judges"][1]["max_tokens"] >= 20000


def test_build_open_ctx_missing_credentials_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_judge_env(monkeypatch)
    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text(json.dumps({"1.1.1": {"prompt": "ok"}}), encoding="utf-8")
    task_cfg = {
        "dataset": "SoMBench",
        "open_judge": "rubric",
        "rubric": {"prompts_file": "prompts.json", "key_field": "dim", "max_score": 10},
        "judge": {"api_key": "${SOMBENCH_JUDGE_API_KEY}", "api_url": "${SOMBENCH_JUDGE_API_URL}"},
    }
    with pytest.raises(ValueError, match="api_key"):
        build_open_ctx(task_cfg, "rubric", task_dir=tmp_path)


# --------------------------------------------------------------------------- #
# 5. End-to-end metric stage metadata, experiment_config, secret stripping    #
# --------------------------------------------------------------------------- #
def test_run_metric_stage_records_judge_metadata_v2_and_v1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("SOMBENCH_JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("SOMBENCH_JUDGE_API_URL", "https://example.invalid/v1")

    # 4 Q4 items with judge pairs: (7,7)=7.0, (6,8)=7.0, (7,8)=7.5, (8,8)=8.0.
    # Under v1 (>=7.0): 4/4 pass (accuracy=1.0). Under v2 (>=7.5): 2/4 pass (accuracy=0.5).
    records = []
    for idx in range(4):
        rec = _sample_q4_record(f"q4_{idx}")
        rec["sample_index"] = idx
        records.append(rec)

    score_map = {
        "claude-opus-5-5": [7, 6, 7, 8],
        "deepseek-v4.1-flash": [7, 8, 8, 8],
        "gpt-6-astra": [7, 8, 8, 8],
    }

    created_configs: List[Dict[str, Any]] = []

    def _fake_create_llm_client(cfg: Dict[str, Any]):
        created_configs.append(dict(cfg))
        model = cfg["model_name"]
        return _FakeJudgeClient(model, score_map[model])

    monkeypatch.setattr(runner, "create_llm_client", _fake_create_llm_client)

    task_cfg = load_task_config(str(REPO_ROOT / "tasks" / "SoMBench" / "config.yaml"))

    # Run from repo root so tasks/SoMBench/q4_judge_prompts.json resolves naturally.
    monkeypatch.chdir(REPO_ROOT)

    # --- Default v2 run ---
    out_v2 = tmp_path / "exp_v2"
    out_v2.mkdir()
    write_prediction_file(out_v2, records)
    metrics_path_v2 = run_metric_stage(task_cfg, {"protocol": "cot", "judge_version": None}, out_v2)

    payload_v2 = json.loads(metrics_path_v2.read_text(encoding="utf-8"))
    assert payload_v2["avg_metrics"]["accuracy"] == pytest.approx(0.5)
    assert payload_v2["avg_metrics"]["dimensions"]["q4_score"]["overall"]["acc"] == pytest.approx(7.375)
    assert payload_v2["judge_metadata"] == {
        "open_judge_mode": "rubric",
        "judge_version": "v2",
        "judge_models": ["claude-opus-5-5", "deepseek-v4.1-flash"],
        "pass_threshold": 7.5,
    }
    detailed_v2 = [
        json.loads(line)
        for line in (out_v2 / "detailed_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["is_correct"] for row in detailed_v2] == [False, False, True, True]
    assert all(row["judge_version"] == "v2" for row in detailed_v2)
    assert all(row["pass_threshold"] == 7.5 for row in detailed_v2)
    assert all(row["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash"] for row in detailed_v2)

    # Verify both v2 judge configs received unified 32768 max_tokens and >= 420s timeout.
    opus_cfgs = [c for c in created_configs if c["model_name"] == "claude-opus-5-5"]
    ds_cfgs = [c for c in created_configs if c["model_name"] == "deepseek-v4.1-flash"]
    assert len(opus_cfgs) == 1
    assert opus_cfgs[0]["max_tokens"] == 32768
    assert opus_cfgs[0]["temperature"] == 0.0
    assert opus_cfgs[0]["timeout"] >= 420.0
    assert len(ds_cfgs) == 1
    assert ds_cfgs[0]["max_tokens"] == 32768
    assert ds_cfgs[0]["temperature"] == 0.0
    assert ds_cfgs[0]["timeout"] >= 420.0

    # --- Legacy v1 run ---
    out_v1 = tmp_path / "exp_v1"
    out_v1.mkdir()
    write_prediction_file(out_v1, records)
    metrics_path_v1 = run_metric_stage(task_cfg, {"protocol": "cot", "judge_version": "v1"}, out_v1)

    payload_v1 = json.loads(metrics_path_v1.read_text(encoding="utf-8"))
    assert payload_v1["avg_metrics"]["accuracy"] == pytest.approx(1.0)
    assert payload_v1["avg_metrics"]["dimensions"]["q4_score"]["overall"]["acc"] == pytest.approx(7.375)
    assert payload_v1["judge_metadata"] == {
        "open_judge_mode": "rubric",
        "judge_version": "v1",
        "judge_models": ["gpt-6-astra", "claude-opus-5-5"],
        "pass_threshold": 7.0,
    }
    detailed_v1 = [
        json.loads(line)
        for line in (out_v1 / "detailed_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["is_correct"] for row in detailed_v1] == [True, True, True, True]
    assert all(row["judge_version"] == "v1" for row in detailed_v1)
    assert all(row["pass_threshold"] == 7.0 for row in detailed_v1)
    assert all(row["judge_models"] == ["gpt-6-astra", "claude-opus-5-5"] for row in detailed_v1)


def test_load_experiment_config_and_save_config_sanitization(tmp_path: Path) -> None:
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "llm": {"model_name": "demo", "api_key": "secret-llm", "api_url": "https://llm.invalid/v1"},
                "protocol": "cot",
                "stage": "metric",
                "datasets": ["SoMBench"],
                "judge_version": "v1",
            }
        ),
        encoding="utf-8",
    )
    loaded = runner.load_experiment_config(str(cfg_path))
    assert loaded["judge_version"] == "v1"

    bad_cfg_path = tmp_path / "bad_exp.yaml"
    bad_cfg_path.write_text(
        yaml.safe_dump({"llm": {"model_name": "demo"}, "judge_version": "v9"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown rubric judge_version"):
        runner.load_experiment_config(str(bad_cfg_path))

    # save_config strips api_key / api_url / base_url from all judge & llm blocks.
    out_dir = tmp_path / "saved"
    out_dir.mkdir()
    save_config(
        out_dir,
        {
            "dataset": "SoMBench",
            "judge_version": "v2",
            "judge": {"api_key": "s0", "api_url": "https://u0", "max_workers": 8},
            "judge1": {"model_name": "m1", "api_key": "s1", "base_url": "https://u1"},
            "judges": [{"model_name": "m2", "api_key": "s2", "api_url": "https://u2"}],
        },
        loaded,
    )
    saved = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    raw_text = (out_dir / "config.json").read_text(encoding="utf-8")
    for secret in ("secret-llm", "s0", "s1", "s2", "https://u0", "https://u1", "https://u2", "https://llm.invalid"):
        assert secret not in raw_text
    assert saved["dataset_config"]["judge"] == {"max_workers": 8}
    assert saved["dataset_config"]["judge1"] == {"model_name": "m1"}
    assert saved["dataset_config"]["judges"] == [{"model_name": "m2"}]


def test_cli_exposes_judge_version_flag() -> None:
    import subprocess

    for script in (REPO_ROOT / "run_eval.py", REPO_ROOT / "tasks" / "SoMBench" / "run.py"):
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--judge-version" in proc.stdout
        assert "{v1,v2}" in proc.stdout


def test_f1_mode_unaffected() -> None:
    ctx = build_open_ctx({"dataset": "FictionalQA", "open_judge": "f1"}, "f1")
    assert ctx.mode == "f1"
    assert ctx.threshold == 0.5
    assert ctx.judge_version is None
    assert ctx.metadata() == {
        "open_judge_mode": "f1",
        "judge_models": [],
        "pass_threshold": 0.5,
    }


def test_llm_simple_mode_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="judge1"):
        build_open_ctx({"dataset": "CustomQA", "open_judge": "llm_simple"}, "llm_simple")

    monkeypatch.setattr(runner, "create_llm_client", lambda cfg: _FakeJudgeClient(cfg["model_name"], [1]))
    ctx = build_open_ctx(
        {
            "dataset": "CustomQA",
            "open_judge": "llm_simple",
            "judge1": {"model_name": "binary-judge", "api_key": "k", "api_url": "https://u.invalid/v1"},
        },
        "llm_simple",
    )
    assert ctx.mode == "llm_simple"
    assert ctx.judge_models == ["binary-judge"]
    assert ctx.judge_version is None
    assert ctx.threshold is None


def test_run_metric_stage_voting_protocol_records_judge_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")

    # 2 repeats for 1 open Q4 sample under del_tom voting protocol (collapses to repeat 0).
    rec0 = _sample_q4_record("q4_vote")
    rec0["repeat"] = 0
    rec0["protocol"] = "del_tom"
    rec1 = _sample_q4_record("q4_vote")
    rec1["repeat"] = 1
    rec1["protocol"] = "del_tom"

    score_map = {
        "claude-opus-5-5": [7],
        "deepseek-v4.1-flash": [8],
    }
    monkeypatch.setattr(
        runner,
        "create_llm_client",
        lambda cfg: _FakeJudgeClient(cfg["model_name"], score_map[cfg["model_name"]]),
    )
    monkeypatch.chdir(REPO_ROOT)

    out_dir = tmp_path / "exp_del_tom"
    out_dir.mkdir()
    write_prediction_file(out_dir, [rec0, rec1])

    task_cfg = load_task_config(str(REPO_ROOT / "tasks" / "SoMBench" / "config.yaml"))
    metrics_path = run_metric_stage(task_cfg, {"protocol": "del_tom", "judge_version": None}, out_dir)
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["avg_metrics"]["accuracy"] == pytest.approx(1.0)
    assert payload["judge_metadata"] == {
        "open_judge_mode": "rubric",
        "judge_version": "v2",
        "judge_models": ["claude-opus-5-5", "deepseek-v4.1-flash"],
        "pass_threshold": 7.5,
    }


