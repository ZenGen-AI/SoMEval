# SoMEval

**English** | [简体中文](README_zh.md)

A standardized question-answering evaluation framework for Theory of Mind and social cognition benchmarks. SoMEval supports model prediction, automatic judging, metric aggregation, visualization, reporting, and a feedback-driven data synthesis and quality filtering workflow.

| Workflow | Entry point | Configuration | Purpose |
|---|---|---|---|
| Evaluation | `python run_eval.py` | `experiment_config.yaml` | Predict, judge, aggregate metrics, and plot results |
| Feedback | `python run_feedback.py` | `feedback/config.yaml` | Diagnose model failures, synthesize samples, and remove test overlaps and duplicates |
| Filter | `python run_filter.py` | `filter/config.yaml` | Assess difficulty and answerability, detect shortcuts, repair samples, and export training data |
| Reports | `python report/generate_*.py` | `report/tables_config.yaml` | Generate Markdown tables and HTML reports |

## Contents

- [Installation and datasets](#installation-and-datasets)
- [Standard data format](#standard-data-format)
- [Evaluation](#evaluation)
- [Feedback: synthesize data from model failures](#feedback-synthesize-data-from-model-failures)
- [Filter: assess and repair training data](#filter-assess-and-repair-training-data)
- [Repository structure](#repository-structure)
- [Adding datasets and models](#adding-datasets-and-models)
- [Troubleshooting](#troubleshooting)
- [Documentation](#documentation)

## Installation and datasets

Use Python 3.10 or later, preferably in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download normalized datasets by supplying the dataset repository ID:

```bash
bash download_datasets.sh <dataset-repository-id>
# Alternatively:
DATASET_REPO=<dataset-repository-id> bash download_datasets.sh
```

You can also place your own normalized Parquet files under `datasets/<dataset>/`. Dataset files are distributed separately from this code repository. See [the dataset overview](docs/datasets.md) for sources, transformations, and judging methods.

SoMEval works with OpenAI-compatible APIs, including local inference servers. Store API credentials in environment variables and reference them as `${ENV_VAR}` in YAML. Configure the endpoint for your provider:

```bash
export OPENAI_API_KEY='your-api-key'
export OPENAI_BASE_URL='http://127.0.0.1:8000/v1'
```

For a local server without authentication, use a dummy key such as `not-needed`. Local overrides can be stored in ignored `*.local.yaml` files. For example:

```bash
cp experiment_config.yaml experiment_config.local.yaml
python run_eval.py --experiment-config experiment_config.local.yaml
```

## Standard data format

All datasets use a common schema before evaluation:

```json
{
  "story": "Background story",
  "question": "Question text",
  "answer": {
    "correct_answers": ["Correct answer"],
    "wrong_answers": ["Distractor 1", "Distractor 2"]
  },
  "meta": {
    "id": "optional-sample-id",
    "ability": "optional grouping field",
    "lang": "en"
  }
}
```

- `correct_answers` is always a list of strings.
- Without distractors, a question with one correct answer is open-ended (`open`). The dataset selects its judging method.
- Questions with multiple correct answers use `mcq_multi`; other choice questions use `mcq_single`.
- `mcq_grouped` bundles multiple subquestions into one prompt. Every subquestion must be correct for the whole item to pass. EmoBench uses this for paired emotion and cause questions.
- Dataset-specific grouping fields belong in `meta`. Metrics and visualizations use these fields.

Dataset prompt hooks live in `tasks/<dataset>/prompt.py`: `build_prompt`, `build_system_prompt`, and optional `prepare_samples`. Missing hooks fall back to the generic implementation. All 19 datasets include prompt modules. See [adding a dataset](docs/add_new_dataset.md) for the hook contracts.

## Evaluation

### 1. Configure models and datasets

Edit `experiment_config.yaml`:

```yaml
llm:
  model_name: MyModel
  api_key: ${OPENAI_API_KEY}
  api_url: ${OPENAI_BASE_URL}
  max_workers: 16

protocol: cot                  # direct | direct_think | cot | del_tom
stage: all                     # predict | metric | visualize | all
datasets:
  - BigToM
  - EmoBench
  - FanToM
  - HiToM
  - SocialIQA
  - ToMBench

max_samples: 0                 # 0 = all samples; use 3–30 for a quick check
normalized_datasets_path: datasets
results_path: results
figures_path: figures
```

Optional: set `llm.reasoning_effort` (for example, `xhigh`) only if the prediction endpoint supports that value. Omit it or use `null` to send no effort field. The direct protocol disables thinking. A requested level does not establish equivalent compute across providers. This option does not configure rubric judges or agents.

Use a different `model_name` for each evaluated model: it determines the result directory. The checked-in configuration limits evaluation to 40 samples per dataset; set `max_samples: 0` for a full run. Subsampling uses a fixed seed.

The selected protocol controls temperature, token limits, thinking, system instructions, answer extraction, and the number of samples. Keep connection settings in `llm`; see [protocol details](docs/protocols.md) for the sampling presets.

Choice questions use rule-based extraction of `\boxed{}` answers and need no judge model. Open-ended judging is configured independently in `tasks/<dataset>/config.yaml`, using `f1`, `llm_simple`, or `rubric`, with judge credentials where required.

For local inference, start an OpenAI-compatible server and point `api_url` at it:

```bash
vllm serve /path/to/model --port 8000
# For a Qwen model with reasoning support:
vllm serve /path/to/Qwen3-8B --port 8000 --reasoning-parser qwen3
curl http://127.0.0.1:8000/v1/models
```

See [model integration](docs/add_new_model.md) for provider examples. For agent evaluation, use the template and contract described in [agent evaluation](docs/agent_eval.md):

```bash
python run_eval.py --experiment-config experiment_config_agent.yaml
```

### 2. Run the pipeline

```bash
# All datasets listed in the experiment configuration:
python run_eval.py

# A single dataset:
python tasks/ToMBench/run.py
```

Choose the stage in the configuration:

| Stage | Behavior |
|---|---|
| `predict` | Generate `prediction.jsonl` |
| `metric` | Judge existing predictions and write metrics |
| `visualize` | Plot existing metrics |
| `all` | Predict, judge, and visualize |

Metric and visualization stages reuse the latest experiment. Select an existing experiment explicitly with:

```bash
python run_eval.py --exp-dir <experiment-suffix>
```

### SoMBench Q4 rubric judges

SoMBench Q4 uses story-aware rubric scoring and averages two judges. The `judge_version` preset chooses models and the passing threshold:

| Version | Judges | Passing threshold |
|---|---|---|
| `v2` (default) | `claude-opus-5-5` + `deepseek-v4.1-flash` | Average score ≥ 7.5 |
| `v1` (legacy) | `gpt-6-astra` + `claude-opus-5-5` | Average score ≥ 7.0 |

```bash
python run_eval.py --judge-version v1
python tasks/SoMBench/run.py --judge-version v1
```

Version precedence is CLI, experiment configuration, dataset configuration, then the default `v2`. Explicit judge settings and `open_threshold` override preset values. Preset judges use temperature 0, a 32,768-token budget, and a 420-second timeout. Compatible token-limit errors trigger step-down retries at 24,576, 16,384, and 8,192 tokens.

Credentials resolve from explicit per-judge settings, `SOMBENCH_JUDGE{1,2}_API_{KEY,URL}`, shared `SOMBENCH_JUDGE_API_{KEY,URL}`, and finally `OPENAI_API_KEY` / `OPENAI_BASE_URL`. Judge version, model names, and passing threshold are recorded with the results. See [the dataset configuration](tasks/SoMBench/config.yaml).

### 3. Inspect results

```text
results/<dataset>/<model_name>/exp_<timestamp>/
├── config.json              # Experiment configuration with credentials redacted
├── prediction.jsonl         # Raw predictions and sample context
├── detailed_metrics.jsonl   # Per-sample judging results
└── metrics.json             # Aggregated metrics
```

`prediction.jsonl` stores identifiers, story, question, answer choices, shuffled option mappings, prompt, protocol, and raw output in `pred.content` / `pred.reasoning`. Judgments such as `is_correct` belong to metric outputs. `metrics.json` contains averaged metrics in `avg_metrics`; per-repeat judgments are stored in `detailed_metrics.jsonl`. The `by_*` fields expose dataset-specific groups.

### 4. Visualize and report

The visualization stage reads metrics without dataset-specific plotting code. It creates group bar charts, heatmaps for composite groups, rubric score charts, and judge comparison plots when applicable. Multiple result paths enable model comparisons.

```bash
python -m src.visualization \
  --results results/SoMBench/MyModel/exp_xxxx --out figures/SoMBench

python report/generate_dataset_tables.py
python report/generate_summary.py
python report/generate_html_report.py
```

Use `report/tables_config.yaml` to choose result paths, datasets, models, display names, and experiment suffixes. Generated reports go to `tables/` by default. See [visualization](docs/visualization.md), [tables](docs/generate_tables.md), and [summaries](docs/generate_summary.md).

## Feedback: synthesize data from model failures

Feedback turns evaluation mistakes into new training candidates:

1. Load incorrect predictions from one or more model runs.
2. Diagnose failure patterns by ability or dimension.
3. Synthesize new samples from diagnosis reports.
4. Remove overlaps with the test set and duplicates within the candidates using MinHash LSH and Jaccard similarity.
5. Write datasets and a summary report.

Edit `feedback/config.yaml` or copy `feedback/config.example.yaml` to an ignored local configuration. Set the synthesis model name, result model names, target dataset, and desired sample counts:

```yaml
stage: all                    # all | load | diagnose | synth | dedupe
max_bad_cases: 0
synthesis_model:
  model_name: your-synthesis-model
  api_key: ${OPENAI_API_KEY}
  api_url: ${OPENAI_BASE_URL}
  max_workers: 16
  max_tokens: 32768
  temperature: 0.6
  enable_thinking: false
output_path: feedback_output
predictions_root: results
leakage_guard:
  test_root: datasets
  threshold: 0.6
  internal_threshold: 0.85
  num_perm: 128
  ngram: 4
synthesis_datasets:
  - name: ToMBench
    target_samples: 50
    samples_per_report: 5
    models:
      - name: MyModel
        exp: null             # null selects the latest experiment
```

```bash
python run_feedback.py
# Or select a private local configuration:
python run_feedback.py --config feedback/config.local.yaml
```

`load` and `dedupe` operate locally without model credentials. Use `diagnose` or `synth` to resume from intermediate files. Provide the normalized test data at `leakage_guard.test_root` before deduplication.

Final datasets are written to `feedback_output/datasets/<dataset>.parquet`, intermediate files to `feedback_output/_intermediate/`, and the report to `feedback_output/SUMMARY.md`. Dedicated synthesis schemas cover BigToM, EmoBench, FanToM, HiToM, SocialIQA, ToMBench, and SoMBench; other datasets use the fallback schema. See [the Feedback guide](feedback/README.md) and [workflow overview](feedback/OVERVIEW.md).

## Filter: assess and repair training data

Filter evaluates each Parquet split, assigns quality labels, repairs unsuitable samples, and exports retained training data. The pipeline uses:

1. A simple model for pass@k difficulty estimates.
2. A strong model for answerability checks.
3. Shortcut probes that remove the story, question, or options.
4. Iterative repair of easy, unanswerable, or shortcut-dependent samples.
5. Finalization that retains `hard` and `medium` samples.

Place input files under `train_datasets/<dataset>/*.parquet`. To filter Feedback output, copy each generated Parquet file into the corresponding dataset directory, for example:

```bash
mkdir -p train_datasets/ToMBench
cp feedback_output/datasets/ToMBench.parquet train_datasets/ToMBench/synthetic.parquet
```

```yaml
datasets:
  - BigToM
models:
  strong:
    model_name: your-strong-model
    api_key: ${OPENAI_API_KEY}
    api_url: ${OPENAI_BASE_URL}
  simple:
    model_name: your-simple-model
    api_key: ${OPENAI_API_KEY}
    api_url: ${OPENAI_BASE_URL}
paths:
  input_root: train_datasets
  output_root: filter_output
sampling:
  enabled: true
  max_samples: 10
pass_k: 3
shortcut_k: 3
repair_enabled: true
max_iter: 2
```

The checked-in config and `filter/config.example.yaml` include additional model options. Increase or disable sampling for full runs. Each model role can use its own credentials and endpoint.

```bash
python run_filter.py
python run_filter.py --config filter/config.local.yaml
```

Results include `filter_output/_intermediate/<dataset>/split_<split>/eval_iter<N>/`, retained data at `filter_output/datasets/<dataset>_filtered.parquet`, and `filter_output/SUMMARY_REPORT.md`. Logs are written to `logs/`. See [the Filter guide](filter/README.md), [evaluators](filter/eval/README.md), and [repair](filter/repair/README.md).

## Repository structure

```text
SoMEval/
├── README.md / README_zh.md   # English and Chinese entry points
├── run_eval.py               # Evaluation
├── run_feedback.py           # Failure diagnosis and data synthesis
├── run_filter.py             # Quality filtering and repair
├── experiment_config*.yaml   # Model and agent evaluation configurations
├── src/
│   ├── evaluation/           # Prediction, judging, protocols, metrics, storage
│   ├── llm/                  # Text, structured-output, and agent clients
│   ├── dataloader/           # Normalized Parquet loading
│   └── visualization/        # Plots from metric outputs
├── tasks/<dataset>/          # Dataset configuration, prompts, runner, metrics
├── feedback/                 # Diagnosis, synthesis, and deduplication
├── filter/                   # Evaluation, labels, repair, and finalization
├── agents/                   # Agent runtime and submission template
├── report/                   # Tables and HTML reports
├── docs/                     # Detailed documentation
├── tests/                    # Regression tests
└── requirements.txt
```

Datasets, model outputs, reports, and logs are generated or supplied locally and excluded from version control.

## Adding datasets and models

To add a dataset, normalize its data, create `tasks/<dataset>/{config.yaml,run.py,metrics.py}`, add optional prompt hooks, and register it in the experiment's dataset list. Open-ended datasets also select an `open_judge` mode. See [the dataset integration guide](docs/add_new_dataset.md).

To evaluate a new OpenAI-compatible model, change the `llm` connection settings and `model_name`. See [the model integration guide](docs/add_new_model.md).

## Troubleshooting

- **Connection refused:** verify that the server is running and that `api_url` points to its OpenAI-compatible API root.
- **Rate limits:** lower `max_workers`. Check your provider's token budget and thinking-mode constraints.
- **Thinking behavior:** the evaluation protocol controls it; reasoning is stored in `pred.reasoning` when available.
- **Structured output unsupported:** `StructureClient` falls back from native parsing to prompt-guided JSON extraction.
- **Unset model environment variables:** export the variables referenced by your YAML before running. Feedback and Filter reject unresolved model credential placeholders before making requests.
- **No data or predictions found:** verify dataset names and input roots. Feedback model names must match directories under `results/<dataset>/`.

## Documentation

| Guide | Content |
|---|---|
| [Datasets](docs/datasets.md) | The 19 supported datasets, sources, transformations, and judging |
| [Protocols](docs/protocols.md) | Sampling, prompts, extraction, shuffling, and voting |
| [Visualization](docs/visualization.md) | Plots and model comparisons |
| [Add a dataset](docs/add_new_dataset.md) | Schema, prompt hooks, and judging |
| [Add a model](docs/add_new_model.md) | Model connections and result inspection |
| [Agent evaluation](docs/agent_eval.md) | Runtime, request contract, and template |
| [Feedback](feedback/README.md) | Failure diagnosis and synthesis |
| [Filter](filter/README.md) | Difficulty, answerability, shortcuts, and repair |
| [Reports](report/README.md) | Tables, summaries, and bad-case analysis |
| [Metric tables](docs/tasks/README.md) | Dataset-specific metric definitions |

Released under the [Apache License 2.0](LICENSE).
