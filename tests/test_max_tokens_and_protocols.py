"""Unit tests for v2/v1 rubric judge max_tokens alignment, preset merging, HTTP 400 step-down, and 32k protocols."""

from __future__ import annotations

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
from src.evaluation.open_judge import (
    RUBRIC_JUDGE_PRESETS,
    RubricResult,
    get_rubric_judge_preset,
    resolve_rubric_judge_config,
)
from src.evaluation.protocols import (
    PROTOCOLS,
    llm_overrides_for,
    sampling_params_for_v4,
)
from src.llm.content_client import ContentClient
from src.llm.structure_client import StructureClient


class _FakeAPIError(Exception):
    """Lightweight HTTP status error stub (avoids httpx dependency differences)."""

    def __init__(self, status_code: int, message: str, body: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.body = body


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
# 1. v2 & v1 rubric judge presets aligned to max_tokens=32768                 #
# --------------------------------------------------------------------------- #
def test_v2_and_v1_presets_use_32768_max_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")

    v2 = get_rubric_judge_preset("v2")
    assert v2["threshold"] == 7.5
    assert [j["model_name"] for j in v2["judges"]] == ["claude-opus-5-5", "deepseek-v4.1-flash"]
    for judge_cfg in v2["judges"]:
        assert judge_cfg["max_tokens"] == 32768
        assert judge_cfg["temperature"] == 0.0
        assert judge_cfg["timeout"] == 420.0
        assert judge_cfg["top_k"] is None
        assert judge_cfg["presence_penalty"] is None
        assert judge_cfg["enable_thinking"] is True

    v1 = get_rubric_judge_preset("v1")
    assert v1["threshold"] == 7.0
    assert [j["model_name"] for j in v1["judges"]] == ["gpt-6-astra", "claude-opus-5-5"]
    for judge_cfg in v1["judges"]:
        assert judge_cfg["max_tokens"] == 32768
        assert judge_cfg["temperature"] == 0.0
        assert judge_cfg["timeout"] == 420.0


# --------------------------------------------------------------------------- #
# 2. Preset merge when user explicitly names a preset model in config.yaml    #
# --------------------------------------------------------------------------- #
def test_explicit_preset_model_name_inherits_preset_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_judge_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")

    # Explicit judge1 & judge2 with preset model names (as in uncommented SoMBench config.yaml)
    spec = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judge": {"max_workers": 4},
            "judge1": {
                "model_name": "claude-opus-5-5",
                "api_key": "k1",
                "api_url": "https://j1.invalid/v1",
            },
            "judge2": {
                "model_name": "deepseek-v4.1-flash",
                "api_key": "k2",
                "api_url": "https://j2.invalid/v1",
            },
        }
    )
    assert spec["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash"]
    for jcfg in spec["judges"]:
        assert jcfg["temperature"] == 0.0
        assert jcfg["max_tokens"] == 32768
        assert jcfg["timeout"] == 420.0
        assert jcfg["top_k"] is None
        assert jcfg["presence_penalty"] is None
        assert jcfg["enable_thinking"] is True
        assert jcfg["max_workers"] == 4

    # Single explicit preset model must keep preset defaults AND NOT append a second judge.
    spec_single = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judge1": {
                "model_name": "claude-opus-5-5",
                "max_tokens": 16384,
                "temperature": 0.1,
            },
        }
    )
    assert spec_single["judge_models"] == ["claude-opus-5-5"]
    j1 = spec_single["judges"][0]
    assert j1["max_tokens"] == 16384  # explicit override respected
    assert j1["temperature"] == 0.1   # explicit override respected
    assert j1["timeout"] == 420.0     # preset default inherited
    assert j1["top_k"] is None        # preset default inherited
    assert j1["presence_penalty"] is None

    # Explicit judges / judge_models lists also inherit preset defaults for known preset models.
    spec_list = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judges": [
                "claude-opus-5-5",
                {"model_name": "deepseek-v4.1-flash", "max_tokens": 24576, "timeout": 600},
                {"model_name": "gpt-6-astra"},
            ],
        }
    )
    assert spec_list["judge_models"] == ["claude-opus-5-5", "deepseek-v4.1-flash", "gpt-6-astra"]
    assert spec_list["judges"][0]["temperature"] == 0.0
    assert spec_list["judges"][0]["max_tokens"] == 32768
    assert spec_list["judges"][1]["temperature"] == 0.0
    assert spec_list["judges"][1]["max_tokens"] == 24576
    assert spec_list["judges"][1]["timeout"] == 600
    assert spec_list["judges"][2]["temperature"] == 0.0
    assert spec_list["judges"][2]["max_tokens"] == 32768
    assert spec_list["judges"][2]["timeout"] == 420.0

    spec_models = resolve_rubric_judge_config(
        {
            "dataset": "SoMBench",
            "open_judge": "rubric",
            "judge_models": ["claude-opus-5-5", "deepseek-v4.1-flash"],
        }
    )
    for jcfg in spec_models["judges"]:
        assert jcfg["temperature"] == 0.0
        assert jcfg["max_tokens"] == 32768
        assert jcfg["timeout"] == 420.0


# --------------------------------------------------------------------------- #
# 3. Safe HTTP 400 max_tokens step-down fallback (StructureClient & Content)  #
# --------------------------------------------------------------------------- #
def _fake_create_response(content: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, reasoning=""))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _fake_parse_response(parsed: Any) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, reasoning=""))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def test_structure_client_create_steps_down_on_http_400_max_tokens() -> None:
    seen_max_tokens: List[int] = []

    def _fake_create(**kwargs):
        mt = kwargs["max_tokens"]
        seen_max_tokens.append(mt)
        if mt > 8192:
            raise _FakeAPIError(400, f"Invalid max_tokens={mt}: exceeds model limit 8192")
        return _fake_create_response('{"score": 8, "reason": "ok"}')

    client = StructureClient(
        model_name="claude-opus-5-5",
        api_key="test-key",
        api_url="https://example.invalid/v1",
        temperature=0.0,
        max_tokens=32768,
        top_k=None,
        presence_penalty=None,
        enable_thinking=True,
    )
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))

    resp = client.generate_structure("grade this", RubricResult, max_retry=2, mode="create")
    assert resp.content == RubricResult(score=8, reason="ok")
    assert seen_max_tokens == [32768, 24576, 16384, 8192]
    # Per-request step-down must not permanently mutate client.max_tokens.
    assert client.max_tokens == 32768


def test_structure_client_parse_steps_down_on_http_400_max_tokens() -> None:
    seen_max_tokens: List[int] = []

    def _fake_parse(**kwargs):
        mt = kwargs["max_tokens"]
        seen_max_tokens.append(mt)
        if mt > 16384:
            raise _FakeAPIError(
                400,
                "Bad request",
                body={"error": {"message": f"max_tokens {mt} must be <= 16384"}},
            )
        return _fake_parse_response(RubricResult(score=9, reason="great"))

    client = StructureClient(
        model_name="deepseek-v4.1-flash",
        api_key="test-key",
        api_url="https://example.invalid/v1",
        temperature=0.0,
        max_tokens=32768,
        top_k=None,
        presence_penalty=None,
        enable_thinking=True,
    )
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=_fake_parse)))

    resp = client.generate_structure("grade this", RubricResult, max_retry=1, mode="parse")
    assert resp.content == RubricResult(score=9, reason="great")
    assert seen_max_tokens == [32768, 24576, 16384]


def test_structure_client_does_not_step_down_on_non_max_tokens_or_non_400() -> None:
    # Case A: HTTP 400 without max_tokens mention -> never steps down.
    seen_a: List[int] = []

    def _fake_400_temp(**kwargs):
        seen_a.append(kwargs["max_tokens"])
        raise _FakeAPIError(400, "temperature=0 is not supported")

    client_a = StructureClient(
        model_name="demo",
        api_key="k",
        api_url="https://example.invalid/v1",
        max_tokens=32768,
    )
    client_a._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_400_temp)))
    resp_a = client_a.generate_structure("hi", RubricResult, max_retry=3, mode="create")
    assert resp_a.content is None
    assert seen_a == [32768, 32768, 32768]

    # Case B: HTTP 500 mentioning max_tokens -> never steps down.
    seen_b: List[int] = []

    def _fake_500(**kwargs):
        seen_b.append(kwargs["max_tokens"])
        raise _FakeAPIError(500, "upstream failure while checking max_tokens")

    client_b = StructureClient(
        model_name="demo",
        api_key="k",
        api_url="https://example.invalid/v1",
        max_tokens=32768,
    )
    client_b._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_500)))
    resp_b = client_b.generate_structure("hi", RubricResult, max_retry=2, mode="create")
    assert resp_b.content is None
    assert seen_b == [32768, 32768]

    # Case C: Persistent HTTP 400 max_tokens even at 8192 -> stops cleanly at floor 8192.
    seen_c: List[int] = []

    def _fake_always_400(**kwargs):
        seen_c.append(kwargs["max_tokens"])
        raise _FakeAPIError(400, "max_tokens too large")

    client_c = StructureClient(
        model_name="demo",
        api_key="k",
        api_url="https://example.invalid/v1",
        max_tokens=32768,
    )
    client_c._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_always_400)))
    resp_c = client_c.generate_structure("hi", RubricResult, max_retry=2, mode="create")
    assert resp_c.content is None
    assert seen_c == [32768, 24576, 16384, 8192, 8192]


def test_content_client_steps_down_on_http_400_max_tokens() -> None:
    import openai

    seen_max_tokens: List[int] = []

    def _make_bad_request(msg: str) -> openai.BadRequestError:
        req = SimpleNamespace(headers={})
        resp = SimpleNamespace(status_code=400, headers={}, history=[], next_request=None, request=req)
        return openai.BadRequestError(msg, response=resp, body={"error": {"message": msg}})

    def _fake_create(**kwargs):
        mt = kwargs["max_tokens"]
        seen_max_tokens.append(mt)
        if mt > 8192:
            raise _make_bad_request(f"max_tokens ({mt}) exceeds limit 8192")
        return _fake_create_response("final answer \\boxed{A}")

    client = ContentClient(
        model_name="demo",
        api_key="k",
        api_url="https://example.invalid/v1",
        max_tokens=32768,
    )
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))

    resp = client.generate("question", max_retry=2)
    assert resp.content == "final answer \\boxed{A}"
    assert seen_max_tokens == [32768, 24576, 16384, 8192]
    assert client.max_tokens == 32768

    # Non-max_tokens 400 must not step down ContentClient either.
    seen_non_mt: List[int] = []

    def _fake_create_other_400(**kwargs):
        seen_non_mt.append(kwargs["max_tokens"])
        raise _make_bad_request("invalid model parameter")

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create_other_400)))
    resp_fail = client.generate("question", max_retry=2)
    assert resp_fail.content is None
    assert seen_non_mt == [32768, 32768]


# --------------------------------------------------------------------------- #
# 4. protocols.py aligned to 32768 & runner.py precedence                     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("protocol", "expected_temp", "expected_thinking", "expected_n"),
    [
        ("direct", 0.0, False, 1),
        ("direct_think", 0.6, True, 1),
        ("cot", 0.6, True, 1),
        ("del_tom", 0.6, True, 8),
    ],
)
def test_protocols_all_use_32768_max_tokens(
    protocol: str,
    expected_temp: float,
    expected_thinking: bool,
    expected_n: int,
) -> None:
    assert protocol in PROTOCOLS
    params = sampling_params_for_v4(protocol)
    assert params == {
        "temperature": expected_temp,
        "top_p": 0.95,
        "max_tokens": 32768,
        "n_samples": expected_n,
        "enable_thinking": expected_thinking,
    }
    overrides = llm_overrides_for(protocol)
    assert overrides == {
        "temperature": expected_temp,
        "top_p": 0.95,
        "max_tokens": 32768,
        "enable_thinking": expected_thinking,
    }


def test_runner_protocol_overrides_llm_max_tokens_to_32768(tmp_path: Path) -> None:
    for protocol in PROTOCOLS:
        cfg_path = tmp_path / f"exp_{protocol}.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "llm": {
                        "model_name": "demo",
                        "api_key": "k",
                        "api_url": "https://example.invalid/v1",
                        "max_tokens": 8192,  # protocol must override stale llm.max_tokens
                    },
                    "protocol": protocol,
                }
            ),
            encoding="utf-8",
        )
        loaded = runner.load_experiment_config(str(cfg_path))
        assert loaded["llm_config"]["max_tokens"] == 32768

    # Without protocol, llm.max_tokens from config is preserved as-is.
    cfg_null = tmp_path / "exp_null.yaml"
    cfg_null.write_text(
        yaml.safe_dump(
            {
                "llm": {
                    "model_name": "demo",
                    "api_key": "k",
                    "api_url": "https://example.invalid/v1",
                    "max_tokens": 16384,
                },
                "protocol": None,
            }
        ),
        encoding="utf-8",
    )
    loaded_null = runner.load_experiment_config(str(cfg_null))
    assert loaded_null["llm_config"]["max_tokens"] == 16384
