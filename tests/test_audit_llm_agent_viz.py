"""Regression tests for LLM clients, config, runner, dataloader, agents, and visualization."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_yaml_config, resolve_model_config
from src.dataloader.dataloader import load_dataset
from src.evaluation.agent_launcher import _sanitized_local_env, _wait_subprocess_healthy
from src.llm.agent_client import AgentClient
from src.llm.client import LLMClient
from src.llm.content_client import ContentClient
from src.llm.llm_utils import extract_json, format_schema_for_prompt
from src.llm.structure_client import StructureClient
from src import runner


def test_config_single_pass_env_expansion_and_runner_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_RAW_SECRET", "abc$NOT_AN_ENV_VAR")
    monkeypatch.setenv("MY_URL", "https://example.invalid/v1")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "model": {"api_key": "${MY_RAW_SECRET}", "api_url": "$MY_URL", "model_name": "m"},
        }),
        encoding="utf-8",
    )
    loaded = load_yaml_config(cfg_path)
    assert loaded["model"]["api_key"] == "abc$NOT_AN_ENV_VAR"
    resolved = resolve_model_config(loaded["model"])
    assert resolved["api_key"] == "abc$NOT_AN_ENV_VAR"

    # Unresolved unbraced $VAR must fail loudly
    monkeypatch.delenv("SOMEVAL_UNSET_VAR", raising=False)
    with pytest.raises(ValueError, match="api_url"):
        resolve_model_config({"api_key": "k", "api_url": "$SOMEVAL_UNSET_VAR", "model_name": "m"})

    # Runner rejects invalid shapes
    with pytest.raises(ValueError, match="datasets"):
        runner.load_experiment_config(str(_write_yaml(tmp_path / "bad_ds.yaml", {"datasets": "ToMBench"})))
    with pytest.raises(ValueError, match="dataset_variants"):
        runner.load_experiment_config(str(_write_yaml(tmp_path / "bad_v.yaml", {"datasets": ["ToMBench"], "dataset_variants": {"ToMBench": []}})))
    with pytest.raises(ValueError, match="repeats"):
        runner.load_experiment_config(str(_write_yaml(tmp_path / "bad_r.yaml", {"datasets": ["ToMBench"], "repeats": 0})))
    with pytest.raises(ValueError, match="predictor"):
        runner.load_experiment_config(str(_write_yaml(tmp_path / "bad_p.yaml", {"datasets": ["ToMBench"], "predictor": "bogus"})))


def _write_yaml(path: Path, obj: dict) -> Path:
    path.write_text(yaml.safe_dump(obj), encoding="utf-8")
    return path


def test_llm_clients_usage_think_strip_top_p_and_json_utils():
    # LLMClient._split_think_content handles orphan </think> via rpartition
    assert LLMClient._split_think_content("draft</think>final") == ("final", "draft")

    # ContentClient: nullable usage, finish_reason, whitespace retry (stop), enable_thinking=None strips <think>
    class _FakeCompletions:
        def __init__(self):
            self.calls = 0
            self.last_kwargs = None

        def create(self, **kwargs):
            self.calls += 1
            self.last_kwargs = kwargs
            text = "   \n" if self.calls == 1 else "<think>plan</think>answer"
            fr = "stop" if self.calls == 1 else "length"
            msg = SimpleNamespace(content=text, reasoning_content=None)
            choice = SimpleNamespace(message=msg, finish_reason=fr)
            usage = SimpleNamespace(prompt_tokens=None, completion_tokens=5, total_tokens=None)
            return SimpleNamespace(choices=[choice], usage=usage)

    fake_comp = _FakeCompletions()
    client = ContentClient(
        api_key="k", api_url="https://example.invalid/v1", model_name="m",
        enable_thinking=None, top_p=None, top_k=None, presence_penalty=None,
    )
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=fake_comp))
    resp = client.generate("hello", max_retry=2)
    assert fake_comp.calls == 2
    assert resp.content == "answer"
    assert resp.reasoning == "plan"
    assert resp.finish_reason == "length"
    assert "top_p" not in fake_comp.last_kwargs
    assert "presence_penalty" not in fake_comp.last_kwargs
    assert client.usage.total_completion_tokens == 5

    # ContentClient: empty content + finish_reason='length' returns immediately preserving finish_reason
    class _TruncatedEmptyCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            msg = SimpleNamespace(content="   \n", reasoning_content="long chain")
            choice = SimpleNamespace(message=msg, finish_reason="length")
            return SimpleNamespace(choices=[choice], usage=None)

    trunc_comp = _TruncatedEmptyCompletions()
    trunc_client = ContentClient(api_key="k", api_url="https://example.invalid/v1", model_name="m")
    trunc_client._client = SimpleNamespace(chat=SimpleNamespace(completions=trunc_comp))
    trunc_resp = trunc_client.generate("hello", max_retry=3)
    assert trunc_comp.calls == 1
    assert trunc_resp.content is None
    assert trunc_resp.finish_reason == "length"
    assert trunc_resp.reasoning == "long chain"

    # Historical sampling defaults preserved (07d5950 parity)
    default_cc = ContentClient(api_key="k", api_url="https://example.invalid/v1", model_name="m")
    assert default_cc.top_k == 20 and default_cc.presence_penalty == 2 and default_cc.enable_thinking is False
    default_from_cfg = ContentClient.from_config({"api_key": "k", "api_url": "https://example.invalid/v1", "model_name": "m"})
    assert default_from_cfg.top_k == 20 and default_from_cfg.presence_penalty == 2 and default_from_cfg.enable_thinking is True
    default_sc = StructureClient(api_key="k", api_url="https://example.invalid/v1", model_name="m")
    assert default_sc.top_k == 20 and default_sc.presence_penalty == 2 and default_sc.enable_thinking is True

    # StructureClient: preserves 07d5950 kwargs (omits top_p for Anthropic/temperature=0 compatibility),
    # retries parsed=None, auto-falls back for open-dict schema, and does NOT cache parse=False on transient errors
    class _OpenDictSchema(BaseModel):
        scores: dict[str, float]

    class _SimpleSchema(BaseModel):
        val: int

    class _FakeStructCompletions:
        def __init__(self):
            self.parse_calls = 0
            self.create_calls = 0
            self.seen_top_p = []
            self.parse_behavior = "none"

        def parse(self, **kwargs):
            self.parse_calls += 1
            self.seen_top_p.append(kwargs.get("top_p"))
            if self.parse_behavior == "transient":
                raise RuntimeError("503 service temporarily unavailable")
            if self.parse_behavior == "unsupported":
                raise ValueError("response_format json_schema is not supported")
            if self.parse_behavior == "ok":
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(parsed=_SimpleSchema(val=7), reasoning_content=""), finish_reason="stop")],
                    usage=None,
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=None, reasoning_content=None), finish_reason="stop")],
                usage=None,
            )

        def create(self, **kwargs):
            self.create_calls += 1
            self.seen_top_p.append(kwargs.get("top_p"))
            body = '{"scores": {"a": 1.0}}' if "scores" in kwargs["messages"][-1]["content"] else '{"val": 42}'
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=body, reasoning_content=""), finish_reason="stop")],
                usage=None,
            )

    sc = StructureClient(api_key="k", api_url="https://example.invalid/v1", model_name="m", top_p=0.9)
    fake_sc = _FakeStructCompletions()
    sc._client = SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=fake_sc)), chat=SimpleNamespace(completions=fake_sc))
    out = sc.generate_structure("prompt", _OpenDictSchema, mode="auto", max_retry=2)
    assert out.content is not None and out.content.scores == {"a": 1.0}
    assert fake_sc.create_calls == 1 and fake_sc.parse_calls == 0
    assert fake_sc.seen_top_p == [None]

    # parsed=None in explicit parse mode must retry max_retry times
    fake_sc.parse_behavior = "none"
    res_none = sc.generate_structure("prompt", _SimpleSchema, mode="parse", max_retry=2)
    assert res_none.content is None and fake_sc.parse_calls == 2

    # Transient error in auto mode falls back to create for that call without permanently caching parse=False
    fake_sc.parse_calls = 0
    fake_sc.create_calls = 0
    fake_sc.parse_behavior = "transient"
    res_transient = sc.generate_structure("prompt", _SimpleSchema, mode="auto", max_retry=2)
    assert res_transient.content is not None and res_transient.content.val == 42
    assert _SimpleSchema not in sc._parse_mode_by_schema
    fake_sc.parse_behavior = "ok"
    res_recovered = sc.generate_structure("prompt", _SimpleSchema, mode="auto", max_retry=2)
    assert res_recovered.content is not None and res_recovered.content.val == 7
    assert sc._parse_mode_by_schema[_SimpleSchema] is True

    # extract_json extracts outer dict (not inner nested dict) and rejects bare arrays
    nested = 'prefix {"outer": {"inner": 1}, "ok": true} suffix'
    assert extract_json(nested) == {"outer": {"inner": 1}, "ok": True}
    assert extract_json("[1, 2, 3]") is None

    # format_schema_for_prompt expands $defs/$ref and items
    class _Child(BaseModel):
        x: int

    class _Parent(BaseModel):
        items: list[_Child]

    schema_txt = format_schema_for_prompt(_Parent)
    assert "x: integer" in schema_txt and "array of object" in schema_txt


def test_dataloader_sorted_shards_and_single_parquet(tmp_path):
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    pd.DataFrame([{"id": 2}]).to_parquet(ds_dir / "test-00001.parquet")
    pd.DataFrame([{"id": 1}]).to_parquet(ds_dir / "test-00000.parquet")
    rows = load_dataset("ds/test", datasets_root=tmp_path)
    assert [r["id"] for r in rows] == [1, 2]

    # Direct single parquet file
    single = tmp_path / "single.parquet"
    pd.DataFrame([{"id": 99}]).to_parquet(single)
    assert [r["id"] for r in load_dataset("single.parquet", datasets_root=tmp_path)] == [99]


def test_agent_launcher_env_sanitization_and_exit_detection(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "leak-me-not")
    monkeypatch.setenv("SOMBENCH_JUDGE_API_KEY", "judge-secret")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-secret")
    monkeypatch.setenv("SAFE_CUSTOM_FLAG", "yes")
    env = _sanitized_local_env("/tmp", 8100)
    assert "OPENAI_API_KEY" not in env
    assert "SOMBENCH_JUDGE_API_KEY" not in env
    assert "DEEPSEEK_API_KEY" not in env
    assert env["PORT"] == "8100"

    # _wait_subprocess_healthy fails fast if process exited even if port responds 200
    class _ExitedProc:
        def poll(self):
            return 1

    fake_client = SimpleNamespace(base_url="http://127.0.0.1:1", wait_healthy=lambda **kw: True)
    with pytest.raises(RuntimeError, match="退出"):
        _wait_subprocess_healthy(_ExitedProc(), fake_client, timeout=2.0, health_path="/health")


def test_agent_server_dataclass_and_client_guards(tmp_path, monkeypatch):
    # Create a solution.py that uses from __future__ import annotations + @dataclass
    sol_dir = tmp_path / "sol"
    sol_dir.mkdir()
    (sol_dir / "solution.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Box:\n"
        "    val: str\n\n"
        "def predict(sample, model):\n"
        "    if sample.get('sample_id') == 'bad-serial':\n"
        "        return {1, 2}\n"
        "    if sample.get('sample_id') == 'wrong-sid':\n"
        "        return 'A'\n"
        "    return Box('A').val\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SOLUTION_DIR", str(sol_dir))
    monkeypatch.delitem(sys.modules, "solution", raising=False)
    spec = importlib.util.spec_from_file_location("test_agents_server", REPO_ROOT / "agents" / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.PREDICT)
    monkeypatch.delitem(sys.modules, "solution", raising=False)

    srv = mod.ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Valid request works
        client = AgentClient(
            base_url=f"http://127.0.0.1:{port}",
            timeout="5",
            per_sample_timeout="5",
            max_retries="1",
            model_credentials={"api_url": "https://x", "api_key": "k", "model_name": "m"},
        )
        res = client.batch_generate(
            ["p"],
            payloads=[{
                "sample_id": "ok-1",
                "prompt_type": "mcq_single",
                "lang": "en",
                "story": "S",
                "question": "Q?",
                "options": {"A": "x", "B": "y"},
            }],
        )
        assert res[0].content == "A"
        assert client.http_attempts == 1
        assert client.http_retries == 0

        # 2. Non-serializable prediction returns clean HTTP 500 JSON (non-retryable)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/predict",
            data=json.dumps({
                "sample_id": "bad-serial",
                "prompt_type": "open",
                "lang": "en",
                "story": "S",
                "question": "Q?",
                "model": {"api_url": "https://x", "api_key": "k", "model_name": "m"},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=5)
        assert exc.value.code == 500
        err_body = json.loads(exc.value.read().decode("utf-8"))
        assert err_body["error"]["retryable"] is False

        # 3. Invalid non-dict JSON returns HTTP 400
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/predict",
            data=b"[1, 2]",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc2:
            urllib.request.urlopen(req2, timeout=5)
        assert exc2.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_agent_template_and_mock_servers_extraction(monkeypatch):
    tpl_dir = REPO_ROOT / "agents" / "template"
    monkeypatch.syspath_prepend(str(tpl_dir))
    for mod_name in ("solution", "selftest", "mock_model_server"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    import solution as tpl_solution
    import selftest as tpl_selftest
    import mock_model_server as tpl_mock

    # Standalone letter extraction avoids grabbing 'O' from "Option B"
    hitom_sample = {"prompt_type": "mcq_single", "options": {chr(65 + i): f"loc{i}" for i in range(15)}}
    assert tpl_solution._to_prediction("ANSWER: Option B", hitom_sample) == "B"
    assert tpl_solution._to_prediction("The answer is C", hitom_sample) == "C"

    # Space-separated mcq_grouped
    grp_sample = {
        "prompt_type": "mcq_grouped",
        "sub_questions": [
            {"question": "Q1", "options": {"A": "a", "B": "b"}},
            {"question": "Q2", "options": {"A": "a", "B": "b"}},
        ],
    }
    assert tpl_solution._to_prediction("ANSWER: B A", grp_sample) == ["B", "A"]

    # selftest hard-validates mcq_grouped length and option membership
    assert tpl_selftest.validate("mcq_grouped", ["A"], [], sub_questions=grp_sample["sub_questions"])[0] is False
    assert tpl_selftest.validate("mcq_grouped", ["A", "Z"], [], sub_questions=grp_sample["sub_questions"])[0] is False
    assert tpl_selftest.validate("mcq_grouped", ["A", "B"], [], sub_questions=grp_sample["sub_questions"])[0] is True

    # mock_model_server produces 1 letter per [Q#] block (2 sub-questions, not 4 total letters)
    grp_prompt = tpl_solution._build_prompt(grp_sample)
    fake_ans = tpl_mock._fake_answer(grp_prompt)
    ans_line = fake_ans.split("ANSWER:")[-1].strip()
    assert len(ans_line.split(",")) == 2

    # agents/mock_multicall/_postprocess returns contract-compliant list[str]
    spec = importlib.util.spec_from_file_location("mock_mc", REPO_ROOT / "agents" / "mock_multicall" / "server.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    assert mc._postprocess("Option C and A", "mcq_multi", options={"A": "1", "B": "2", "C": "3"}) == ["A", "C"]
    assert mc._postprocess("B, B", "mcq_grouped", sub_questions=grp_sample["sub_questions"]) == ["B", "B"]


def test_visualization_score_axis_empty_and_labels(tmp_path, monkeypatch):
    import math
    import types

    # Provide a minimal matplotlib stub when matplotlib is not installed in this venv
    # so we can directly inspect ylim/ylabel/NaN handling and filename generation.
    recorded_axes = []

    class _FakeBar:
        def __init__(self, x):
            self._x = x

        def get_x(self):
            return self._x

        def get_width(self):
            return 0.4

    class _FakeAx:
        def __init__(self):
            self.ylim = None
            self.ylabel = None
            self.title = None
            self.bar_values = []
            self.plot_values = []

        def bar(self, xs, vals, **kwargs):
            self.bar_values.append(list(vals))
            return [_FakeBar(x) for x in xs]

        def plot(self, *args, **kwargs):
            if len(args) >= 2:
                self.plot_values.append(list(args[1]))

        def fill(self, *args, **kwargs):
            pass

        def scatter(self, *args, **kwargs):
            pass

        def axhline(self, *args, **kwargs):
            pass

        def imshow(self, *args, **kwargs):
            return object()

        def set_xticks(self, *args, **kwargs):
            pass

        def set_xticklabels(self, *args, **kwargs):
            pass

        def set_yticks(self, *args, **kwargs):
            pass

        def set_yticklabels(self, *args, **kwargs):
            pass

        def set_ylim(self, lo, hi):
            self.ylim = (lo, hi)

        def set_ylabel(self, label):
            self.ylabel = label

        def set_xlabel(self, label):
            pass

        def set_title(self, title, **kwargs):
            self.title = title

        def set_theta_offset(self, *args, **kwargs):
            pass

        def set_theta_direction(self, *args, **kwargs):
            pass

        def set_rlabel_position(self, *args, **kwargs):
            pass

        def text(self, *args, **kwargs):
            pass

        def legend(self, *args, **kwargs):
            pass

    class _FakeFig:
        def __init__(self, axes):
            self.axes = axes

        def tight_layout(self):
            pass

        def colorbar(self, *args, **kwargs):
            pass

        def savefig(self, path, **kwargs):
            Path(path).write_bytes(b"PNG")

    # Always inject our deterministic matplotlib stub so ylim/ylabel/NaN assertions always execute
    # regardless of whether matplotlib is installed in the host environment.
    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda *a, **kw: None
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.rcParams = {}

    def _subplots(nrows=1, ncols=1, **kwargs):
        count = nrows * ncols
        axs = [_FakeAx() for _ in range(count)]
        recorded_axes.extend(axs)
        return _FakeFig(axs), (axs[0] if count == 1 else axs)

    fake_plt.subplots = _subplots
    fake_plt.close = lambda fig: None
    fake_fm = types.ModuleType("matplotlib.font_manager")
    fake_fm.findfont = lambda *a, **kw: None
    fake_fm.FontProperties = lambda **kw: None
    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)
    monkeypatch.setitem(sys.modules, "matplotlib.font_manager", fake_fm)
    monkeypatch.delitem(sys.modules, "src.visualization", raising=False)
    monkeypatch.delitem(sys.modules, "src.visualization.plots", raising=False)
    monkeypatch.delitem(sys.modules, "src.visualization.__main__", raising=False)

    from src.visualization.__main__ import _label_for, _unique_label
    from src.visualization.plots import plot_model_comparison, render_single

    assert plot_model_comparison([], tmp_path) == []

    payload = {
        "avg_metrics": {
            "accuracy": 0.8,
            "dimensions": {
                "q4_score": {"1.1": {"acc": 8.4, "n": 10}, "1.2": {"acc": 9.2, "n": 10}},
            },
        },
        "per_sample_results": [
            {"judge1_score": 8.0, "judge2_score": 8.5},
            {"judge1_score": 7.0, "judge2_score": 7.5},
            {"judge1_score": 9.0, "judge2_score": 8.8},
        ],
    }
    written = render_single(payload, tmp_path / "single", prefix="p_")
    names = {p.name for p in written}
    assert "p_q4_score.png" in names
    assert "p_judge_agreement.png" in names
    assert recorded_axes, "expected matplotlib stub axes to be recorded"
    q4_ax = next(ax for ax in recorded_axes if ax.title == "q4_score")
    assert q4_ax.ylim[1] >= 10.5
    assert q4_ax.ylabel == "Score"

    # Model comparison with missing split & score dimension uses NaN (not 0.0) and adapts y-axis
    recorded_axes.clear()
    payload2 = {
        "avg_metrics": {
            "accuracy": 0.75,
            "dimensions": {
                "q4_score": {"1.1": {"acc": 7.1, "n": 10}, "1.3": {"acc": 8.0, "n": 10}},
            },
        },
    }
    cmp_written = plot_model_comparison([("m1", payload), ("m2", payload2)], tmp_path / "cmp")
    assert any("q4_score" in p.name for p in cmp_written)
    assert recorded_axes
    cmp_ax = next(ax for ax in recorded_axes if ax.title == "q4_score by model" and ax.bar_values)
    assert cmp_ax.ylim[1] >= 10.5
    assert any(math.isnan(v) for series in cmp_ax.bar_values for v in series)

    # _label_for picks rightmost "results" segment, preserves Org/Model paths, and handles direct metrics.json
    p1 = tmp_path / "results" / "work" / "results" / "ToMBench" / "modelA" / "exp_1"
    p1.mkdir(parents=True)
    assert _label_for(str(p1)) == "modelA"
    p_org = tmp_path / "results" / "ToMBench" / "Org" / "ModelX" / "exp_1"
    p_org.mkdir(parents=True)
    assert _label_for(str(p_org)) == "Org__ModelX"
    direct_json = tmp_path / "custom_run" / "metrics.json"
    direct_json.parent.mkdir()
    direct_json.write_text("{}", encoding="utf-8")
    assert _label_for(str(direct_json)) == "custom_run"

    used: set[str] = set()
    assert [_unique_label(name, used) for name in ("modelA", "modelA", "modelA_2")] == [
        "modelA",
        "modelA_2",
        "modelA_2_2",
    ]
