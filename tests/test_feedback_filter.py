"""Exercise migrated workflows with deterministic local model responses."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_yaml_config, resolve_model_config
from src.llm.client import LLMResponse


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _sample(identifier, story="A fictional observer moved a blue token."):
    return {
        "story": story,
        "question": "What color is the token?",
        "answer": {"correct_answers": ["blue"], "wrong_answers": []},
        "meta": {"id": identifier, "lang": "en"},
    }


@pytest.mark.parametrize("missing_field", ["api_key", "api_url", "model_name"])
def test_unresolved_model_settings_fail_without_exposing_credentials(monkeypatch, missing_field):
    monkeypatch.delenv("SOMEVAL_MISSING_TEST_VARIABLE", raising=False)
    config = {"api_key": "fixture-secret", "api_url": "https://example.invalid/v1", "model_name": "fixture"}
    config[missing_field] = "${SOMEVAL_MISSING_TEST_VARIABLE}"
    with pytest.raises(ValueError, match=missing_field) as error:
        resolve_model_config(config)
    assert "fixture-secret" not in str(error.value)


def test_filter_configuration_reaches_all_clients(tmp_path, monkeypatch):
    import filter.base as base
    from filter.pipeline import load_filter_config
    import src.llm.structure_client as structured

    monkeypatch.setenv("SOMEVAL_TEST_KEY", "fixture-key")
    monkeypatch.setenv("SOMEVAL_TEST_URL", "https://example.invalid/v1")
    config = {
        "models": {
            role: {"model_name": role, "api_key": "${SOMEVAL_TEST_KEY}", "api_url": "${SOMEVAL_TEST_URL}"}
            for role in ("strong", "simple")
        },
        "paths": {"input_root": "fixture_input", "output_root": "fixture_output"},
        "nested": [{"value": "${SOMEVAL_TEST_KEY}"}],
    }
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(config))
    assert load_yaml_config(path)["nested"][0]["value"] == "fixture-key"
    monkeypatch.setattr(base, "_CONFIG_PATH", path)
    monkeypatch.setattr(base, "ContentClient", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(structured, "StructureClient", lambda **kwargs: SimpleNamespace(**kwargs))
    assert load_filter_config()["input_root"] == "fixture_input"
    clients = list(base.load_answer_models().values()) + [base.load_judge_client()]
    for client in clients:
        assert client.api_key == "fixture-key"
        assert client.api_url == "https://example.invalid/v1"


def test_feedback_reads_current_judgments_and_runs_synthesis(tmp_path, monkeypatch):
    import run_feedback
    from src import runner
    from src.evaluation.storage import save_metrics, write_prediction_file
    from feedback.stage2_diagnosis import DimensionDiagnosisReport
    from feedback.stage3_synthesis import ToMBenchQuestionFlat, ToMBenchSynthesisOutput

    exp = tmp_path / "results" / "ToMBench" / "fixture-model" / "exp_001"
    exp.mkdir(parents=True)
    records = []
    for i in range(2):
        records.append({
            "sample_id": f"source-{i}", "sample_index": i, "repeat": 0,
            "story": "A fictional observer left before an object moved.",
            "question": "Where will the observer look?",
            "correct_answers": ["old location"], "wrong_answers": ["new location"],
            "correct_letters": ["A"], "pred": {"content": "B", "reasoning": ""},
            "meta": {"ability": "belief", "lang": "en"}, "prompt_type": "mcq_single",
        })
    write_prediction_file(exp, records)
    save_metrics(exp, [{"accuracy": 0.5, "per_sample_results": [
        {"sample_id": "source-0", "repeat": 0, "is_correct": False},
        {"sample_id": "source-1", "repeat": 0, "is_correct": True},
    ]}])
    calls = []

    class FakeSynthesis:
        def batch_generate_structure(self, prompts, schema, **kwargs):
            calls.append(schema)
            if schema is DimensionDiagnosisReport:
                value = schema(
                    dimension="belief", common_error_patterns=["State tracking failed"],
                    primary_cognitive_operation="belief_state_update",
                    recommended_synthesis_themes=["object relocation"],
                    difficulty_distribution={"hard": 1.0},
                )
            else:
                assert schema is ToMBenchSynthesisOutput
                value = schema(questions=[ToMBenchQuestionFlat(
                    story="An imaginary robot painted a triangle silver before hiding it.",
                    question="What color was the triangle? A. silver B. red C. green D. black",
                    correct_letter="A", meta_ability="belief", meta_id="generated-0",
                )])
            return [LLMResponse(content=value, reasoning=None) for _ in prompts]

    monkeypatch.setattr(runner, "create_llm_client", lambda config: FakeSynthesis())
    test_dir = tmp_path / "test_data" / "ToMBench"
    test_dir.mkdir(parents=True)
    pd.DataFrame([_sample("held-out", "A remote fictional lighthouse sent a signal at noon.")]).to_parquet(test_dir / "test.parquet")
    output = tmp_path / "feedback_output"
    config = {
        "stage": "all", "predictions_root": str(tmp_path / "results"), "output_path": str(output),
        "synthesis_model": {"model_name": "fixture", "api_key": "not-needed", "api_url": "https://example.invalid/v1"},
        "synthesis_datasets": [{"name": "ToMBench", "target_samples": 1, "samples_per_report": 1,
                                "models": [{"name": "fixture-model", "exp": None}]}],
        "leakage_guard": {"test_root": str(tmp_path / "test_data")},
    }
    path = tmp_path / "feedback.yaml"
    path.write_text(yaml.safe_dump(config))
    run_feedback.run_pipeline(str(path))
    bad = [json.loads(line) for line in (output / "_intermediate/bad_cases/ToMBench/bad_cases.jsonl").read_text().splitlines()]
    assert len(bad) == 1
    assert bad[0]["sample_idx"] == 0
    assert DimensionDiagnosisReport in calls and ToMBenchSynthesisOutput in calls
    final = pd.read_parquet(output / "datasets/ToMBench.parquet")
    assert len(final) == 1
    assert list(final.iloc[0]["answer"]["correct_answers"]) == ["silver"]
    assert (output / "SUMMARY.md").exists()


def test_feedback_deduplication_removes_test_overlap_and_internal_duplicate(tmp_path):
    from feedback.stage4_lsh_filter import run_stage4_lsh_filter

    test_dir = tmp_path / "tests" / "ToMBench"
    test_dir.mkdir(parents=True)
    leaked = _sample("test-0", "An imaginary clock rang twice in an empty blue room.")
    pd.DataFrame([leaked]).to_parquet(test_dir / "test.parquet")
    novel = _sample("new-0", "A fictional yellow submarine crossed the silent ocean at dawn.")
    duplicate = {**novel, "meta": {"id": "new-1", "lang": "en"}}
    output = tmp_path / "output"
    _write_jsonl(output / "_intermediate/synth_raw/ToMBench/candidates_fixture.jsonl", [leaked, novel, duplicate])
    stats = run_stage4_lsh_filter({"leakage_guard": {"test_root": str(tmp_path / "tests")}}, [{"name": "ToMBench"}], output)
    assert stats["ToMBench"] == {"synth_clean": 1, "synth_dropped_test": 1, "synth_dropped_internal": 1}
    assert len(pd.read_parquet(output / "datasets/ToMBench.parquet")) == 1


class _FilterTextClient:
    def __init__(self, model_name, **kwargs):
        self.model = model_name

    def batch_generate(self, prompts, desc="", **kwargs):
        results = []
        for prompt in prompts:
            if desc.startswith("answerability"):
                content = json.dumps({"label": "answerable", "reason": "Complete fixture"})
            elif "no_options" in desc:
                content = "blue"
            else:
                trial_one = "trial 1/" in desc
                if "easy fixture" in prompt:
                    content = "blue"
                elif "medium fixture" in prompt and trial_one:
                    content = "blue"
                else:
                    content = "orange"
            results.append(LLMResponse(content=content, reasoning=None))
        return results


class _FilterRepairClient:
    def __init__(self, **kwargs):
        pass

    def batch_generate_structure(self, prompts, schema, **kwargs):
        return [LLMResponse(content=schema(
            story="A repaired fixture requires tracking a hidden blue token.",
            question="What color is the token?", correct_answers=["blue"], wrong_answers=[],
        ), reasoning=None) for _ in prompts]


def test_filter_cli_runs_repair_finalize_and_report_with_selected_config(tmp_path, monkeypatch):
    import filter.base as base
    import src.llm.structure_client as structured
    import run_filter

    input_dir = tmp_path / "input" / "ToMBench"
    input_dir.mkdir(parents=True)
    pd.DataFrame([_sample(name, f"A {name} fixture describes a blue token.") for name in ["hard", "medium", "easy"]]).to_parquet(input_dir / "train.parquet")
    output = tmp_path / "output"
    path = tmp_path / "filter.yaml"
    entry = {"api_key": "not-needed", "api_url": "https://example.invalid/v1"}
    path.write_text(yaml.safe_dump({
        "datasets": ["ToMBench"], "models": {role: {**entry, "model_name": role} for role in ["strong", "simple"]},
        "paths": {"input_root": str(tmp_path / "input"), "output_root": str(output)},
        "max_iter": 2, "sampling": {"enabled": False},
    }))
    monkeypatch.setattr(base, "_CONFIG_PATH", base._CONFIG_PATH)
    monkeypatch.setattr(base, "ContentClient", _FilterTextClient)
    monkeypatch.setattr(structured, "StructureClient", _FilterRepairClient)
    monkeypatch.setattr(run_filter, "_setup_logging", lambda: None)
    monkeypatch.setattr(sys, "argv", ["run_filter.py", "--config", str(path)])
    assert run_filter.main() == 0
    final = pd.read_parquet(output / "datasets/ToMBench_filtered.parquet")
    assert {row["id"] for row in final["meta"]} == {"hard", "medium", "easy"}
    repaired = next(row for row in final.to_dict("records") if row["meta"]["id"] == "easy")
    assert "repaired fixture" in repaired["story"]
    assert repaired["meta"]["history"][0]["repair_type"] == "easy"
    labels = pd.read_parquet(output / "_intermediate/ToMBench/split_train/eval_iter1/labels.parquet")
    assert dict(zip(labels.sample_id, labels.label)) == {"hard": "hard", "medium": "medium", "easy": "easy"}
    report = (output / "SUMMARY_REPORT.md").read_text()
    assert "未找到评估结果" not in report
    assert "未生成训练集" not in report
    assert "| ToMBench | 1/1 | 3 | 3 |" in report


def test_dataset_downloader_accepts_explicit_repository_without_network(tmp_path, monkeypatch):
    stub = tmp_path / "hf"
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":/usr/bin:/bin")
    monkeypatch.delenv("DATASET_REPO", raising=False)
    script = str(REPO_ROOT / "download_datasets.sh")
    missing = subprocess.run(["bash", script], capture_output=True, text=True)
    assert missing.returncode == 2
    explicit = subprocess.run(["bash", script, "example/fixture"], capture_output=True, text=True, check=True)
    assert explicit.stdout.splitlines() == ["download", "example/fixture", "--repo-type", "dataset", "--local-dir", "./datasets"]
    monkeypatch.setenv("DATASET_REPO", "example/environment-fixture")
    environment = subprocess.run(["bash", script], capture_output=True, text=True, check=True)
    assert "example/environment-fixture" in environment.stdout
