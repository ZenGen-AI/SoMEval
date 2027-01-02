from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

from src import runner

from .data import load_standardized_data, load_task_config, analyze_question_types
from .judge import judge_repeat
from .metrics import aggregate_metrics
from .paths import build_experiment_dir, find_latest_experiment_dir, save_config
from .prediction import predict_records
from .storage import read_prediction_file, save_metrics, write_prediction_file

logger = logging.getLogger(__name__)


def run_prediction_stage(
    task_config: Dict[str, Any],
    experiment_config: Dict[str, Any],
    output_dir: Path,
) -> Path:
    # predict 阶段只生成 prediction.jsonl，不做 judge 和 metric。
    logger.info("=" * 80)
    logger.info("STAGE 1: PREDICTION")
    logger.info("=" * 80)

    samples = load_standardized_data(task_config, experiment_config)
    if not samples:
        raise ValueError(f"Dataset {task_config['dataset']!r} loaded 0 samples; refusing empty prediction run.")
    repeats = int(experiment_config.get("repeats", 1))
    if repeats < 1:
        raise ValueError(f"experiment_config.repeats must be >= 1, got {repeats!r}")

    # 分析题型分布
    type_info = analyze_question_types(samples)
    max_samples = experiment_config.get("max_samples", 0)

    if max_samples > 0:
        logger.info(f"Dataset: {task_config['dataset']} ({type_info['total']} samples - limited by max_samples={max_samples})")
    else:
        logger.info(f"Dataset: {task_config['dataset']} ({type_info['total']} samples - full dataset)")

    logger.info(f"Question Type: {type_info['question_type']}")

    # 展示第一个样本的输入示例
    if samples:
        example = samples[0]
        logger.info("\n[INPUT EXAMPLE - Sample #0]")
        logger.info(f"Story: {example['story'][:200]}...")
        logger.info(f"Question: {example['question']}")
        logger.info(f"Correct answers: {example['answer']['correct_answers']}")
        logger.info(f"Wrong answers: {example['answer']['wrong_answers'][:2] if len(example['answer']['wrong_answers']) > 2 else example['answer']['wrong_answers']}")

    logger.info(f"\nStarting batch prediction (repeats={experiment_config['repeats']})...")

    if experiment_config.get("agent_mode"):
        records = _predict_via_agent(samples, task_config, experiment_config, output_dir)
    else:
        client = runner.create_content_client(experiment_config["llm_config"])
        pred_kwargs: Dict[str, Any] = {"protocol": experiment_config.get("protocol")}
        if experiment_config.get("scoring_version") is not None:
            pred_kwargs["scoring_version"] = experiment_config["scoring_version"]
        records = predict_records(
            samples,
            task_config["dataset"],
            client,
            experiment_config["repeats"],
            **pred_kwargs,
        )

    # 展示第一个预测结果的输出示例
    if records:
        example_record = records[0]
        logger.info("\n[OUTPUT EXAMPLE - Sample #0, Repeat 0]")
        logger.info(f"Prompt type: {example_record['prompt_type']}")
        logger.info(f"Prompt: {example_record['prompt'][:300]}...")
        logger.info(f"Model response: {json.dumps(example_record['pred']['content'], ensure_ascii=False)}")
        if example_record['pred'].get('reasoning'):
            logger.info(f"Reasoning: {example_record['pred']['reasoning'][:200]}...")

    prediction_path = write_prediction_file(output_dir, records)
    logger.info(f"\n✓ Saved {len(records)} predictions to: {prediction_path}")
    logger.info("=" * 80 + "\n")
    return prediction_path


def _predict_via_agent(
    samples: List[Dict[str, Any]],
    task_config: Dict[str, Any],
    experiment_config: Dict[str, Any],
    output_dir: Path,
) -> List[Dict[str, Any]]:
    """agent 模式预测:本地拉起统一运行时(agents/server.py)加载参赛方 solution.py → 发题 → 写 efficiency.json。

    提交逻辑:参赛方仓库被拉到 agents/ 下(含 solution.py),agent.solution_dir 指向它。框架在评测前
    起 agents/server.py(注入 SOLUTION_DIR + 从 api_url 解析的 PORT)、等 /health 就绪、评完关掉。

    model 凭证(我们部署的统一后端)随每条请求体的 `model` 字段下发给 agent;框架不中转模型请求,
    token 口径回归我们部署的后端侧。这里 efficiency.json 只记框架能直接看到的墙钟与
    agent 端点调用数/违约数。效率只记录、不进排名。
    """
    from src.llm import AgentClient

    from .agent_launcher import launch_local_agent

    agent_config = experiment_config.get("agent_config") or {}
    llm_config = experiment_config["llm_config"]
    has_solution_dir = bool(agent_config.get("solution_dir"))
    has_remote_url = bool(agent_config.get("api_url") or agent_config.get("base_url"))
    if not has_solution_dir and not has_remote_url:
        raise ValueError("agent 配置缺少 solution_dir 或远程 api_url/base_url。")

    client = AgentClient.from_config(agent_config, llm_config)

    # 配了 solution_dir 则本地/容器拉起统一运行时；未配则直连远程端点。
    launcher_cm = launch_local_agent(agent_config, client) if has_solution_dir else nullcontext()
    with launcher_cm:
        if not has_solution_dir:
            health_timeout = float(agent_config.get("health_timeout", 120.0))
            health_path = agent_config.get("health_path", "/health")
            if not client.wait_healthy(timeout=health_timeout, health_path=health_path):
                raise RuntimeError(f"远程 agent 在 {health_timeout:.0f}s 内未就绪: {client.base_url}{health_path}")
        wall_start = time.time()
        pred_kwargs: Dict[str, Any] = {"protocol": None, "agent_mode": True}
        if experiment_config.get("scoring_version") is not None:
            pred_kwargs["scoring_version"] = experiment_config["scoring_version"]
        records = predict_records(
            samples,
            task_config["dataset"],
            client,
            experiment_config["repeats"],
            **pred_kwargs,
        )
        wall_clock = time.time() - wall_start

    effective_samples = len(records) if records else len(samples)
    total = effective_samples or 1
    usage = client.get_usage()
    efficiency: Dict[str, Any] = {
        "dataset": task_config["dataset"],
        "num_samples": effective_samples,
        "wall_clock_seconds": round(wall_clock, 3),
        "seconds_per_sample": round(wall_clock / total, 3),
        # agent /predict 侧的逻辑样本请求数与底层 HTTP 尝试/重试统计。
        "agent_predict_calls": usage.total_calls,
        "agent_http_attempts": getattr(client, "http_attempts", usage.total_calls),
        "agent_http_retries": getattr(client, "http_retries", 0),
        "agent_predict_failed": usage.failed_calls,
        # prediction 违反严格格式(mcq_single 单字符 / mcq_multi 字母数组等)的样本数。
        "format_violations": client.format_violations,
    }

    efficiency_path = output_dir / "efficiency.json"
    efficiency_path.write_text(json.dumps(efficiency, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"✓ 效率指标 -> {efficiency_path}: {json.dumps(efficiency, ensure_ascii=False)}")
    return records


def run_metric_stage(
    task_config: Dict[str, Any],
    experiment_config: Dict[str, Any],
    output_dir: Path,
    *,
    task_dir: Optional[Path] = None,
) -> Path:
    logger.info("=" * 80)
    logger.info("STAGE 2: JUDGE & METRICS")
    logger.info("=" * 80)

    prediction_path = output_dir / "prediction.jsonl"
    if not prediction_path.exists():
        raise FileNotFoundError(f"prediction.jsonl not found in {output_dir}")

    records = read_prediction_file(prediction_path)
    if not records:
        raise ValueError(f"prediction.jsonl is empty in {output_dir}; cannot compute metrics.")
    logger.info(f"Loaded {prediction_path}")

    # 协议严格以记录中保存的 protocol 字段为准（区分显式 null 与字段缺失），避免历史 null 误触 del_tom。
    if "protocol" in records[0]:
        protocol = records[0]["protocol"]
    else:
        protocol = experiment_config.get("protocol")
    scoring_version = experiment_config.get("scoring_version")

    # MCQ 题走 \boxed{} 提取规则判分，只有存在 open 题时才需要按 open_judge 模式建上下文。
    # open_judge 模式 + judge/rubric 参数来自本数据集 config.yaml。
    from .open_judge import DEFAULT_OPEN_JUDGE, build_open_ctx
    open_mode = task_config.get("open_judge", DEFAULT_OPEN_JUDGE)
    has_open = any(record["prompt_type"] == "open" for record in records)
    if has_open:
        resolved_task_dir = (
            Path(task_dir)
            if task_dir is not None
            else (Path(__file__).resolve().parents[2] / "tasks" / task_config["dataset"])
        )
        open_ctx = build_open_ctx(
            task_config,
            open_mode,
            task_dir=resolved_task_dir,
            judge_version=experiment_config.get("judge_version"),
        )
        logger.info(
            f"Open QA judging: mode={open_mode}, version={open_ctx.judge_version}, "
            f"judges={open_ctx.judge_models}, pass_threshold={open_ctx.threshold}."
        )
    else:
        open_ctx = None
        logger.info("All records are MCQ: rule-based grading via \\boxed{} extraction, open judge skipped.")

    judge_metadata = open_ctx.metadata() if open_ctx is not None else None

    # del_tom:把同一 sample 的多次 repeat 折叠成「每样本一条」后多数投票，单次聚合。
    from .protocols import is_voting_protocol
    if is_voting_protocol(protocol):
        from .voting import vote_collapse
        logger.info(f"Protocol '{protocol}': majority voting across {len(records)} predictions...")
        voted_records, voted_results = vote_collapse(records, open_ctx, scoring_version=scoring_version)
        metrics = aggregate_metrics(task_config["dataset"], voted_records, voted_results)
        all_metrics = [metrics]
        logger.info(
            f"✓ Voted: Accuracy={metrics['accuracy']:.4f}, "
            f"Correct={metrics['correct']}/{metrics['total']}"
        )
        metrics_path = save_metrics(output_dir, all_metrics, judge_metadata=judge_metadata)
        logger.info(f"\n✓ Saved metrics to: {metrics_path}")
        logger.info("=" * 80 + "\n")
        return metrics_path

    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[int(record["repeat"])].append(record)

    # metric 按 repeat 独立执行 judge 和聚合，最后统一写入 all_metrics + avg_metrics。
    all_metrics: List[Dict[str, Any]] = []
    for repeat in sorted(grouped):
        logger.info(f"\n--- Repeat {repeat + 1}/{len(grouped)} ---")
        repeat_records = sorted(grouped[repeat], key=lambda item: int(item["sample_index"]))

        # 展示第一个样本的判分输入：open 展示 judge prompt，MCQ 展示提取规则比对信息。
        if repeat == 0 and repeat_records:
            example = repeat_records[0]
            logger.info("\n[JUDGE INPUT EXAMPLE - Sample #0]")
            logger.info(f"Prompt type: {example['prompt_type']}")
            if example["prompt_type"] == "open":
                # judge_prompt 仅适用于 llm_simple；f1/rubric 模式只标注模式名,避免触发 assert。
                logger.info(f"Open judge mode: {open_mode}")
                if open_mode == "llm_simple":
                    from .judge import judge_prompt
                    judge_input = judge_prompt(example, scoring_version=scoring_version)
                    logger.info(f"Judge prompt: {judge_input[:400]}...")
            elif example["prompt_type"] == "mcq_grouped":
                from .judge import rule_judge_grouped
                grouped_preview = rule_judge_grouped(example, scoring_version=scoring_version)
                sub_golds = [s.get("correct_letters") for s in (example.get("meta") or {}).get("sub_questions") or []]
                logger.info(f"Grouped grading: extracted={grouped_preview.get('extracted')} vs sub_correct={sub_golds}")
            else:
                from .prompts import extract_record_choice
                content = (example.get("pred") or {}).get("content") or ""
                extracted = extract_record_choice(example, str(content), scoring_version=scoring_version)
                logger.info(f"Rule-based grading: extracted={extracted} vs correct={example['correct_letters']}")

        per_sample_results = judge_repeat(repeat_records, open_ctx=open_ctx, scoring_version=scoring_version)

        # 展示第一个样本的判分输出
        if repeat == 0 and per_sample_results:
            example_result = per_sample_results[0]
            logger.info("\n[JUDGE OUTPUT EXAMPLE - Sample #0]")
            logger.info(f"Is correct: {example_result['is_correct']}")
            if example_result.get('error_reason'):
                logger.info(f"Error reason: {example_result['error_reason']}")

        metrics = aggregate_metrics(task_config["dataset"], repeat_records, per_sample_results)
        all_metrics.append(metrics)
        logger.info(
            f"✓ Run {repeat + 1}: Accuracy={metrics['accuracy']:.4f}, "
            f"Correct={metrics['correct']}/{metrics['total']}"
        )

    metrics_path = save_metrics(output_dir, all_metrics, judge_metadata=judge_metadata)
    logger.info(f"\n✓ Saved metrics to: {metrics_path}")
    logger.info("=" * 80 + "\n")
    return metrics_path


def run_visualize_stage(
    task_config: Dict[str, Any],
    experiment_config: Dict[str, Any],
    output_dir: Path,
) -> Path:
    # visualize 阶段只读 output_dir/metrics.json，按数据集分组自动出图（数据集无关）。
    logger.info("=" * 80)
    logger.info("STAGE 3: VISUALIZE")
    logger.info("=" * 80)

    metrics_path = output_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.json not found in {output_dir}; 请先跑 stage=metric 或 all。")

    from src.visualization import load_metrics, render_single

    payload = load_metrics(metrics_path)
    model_name = experiment_config["llm_config"]["model_name"]
    figures_dir = Path(experiment_config["figures_path"]) / task_config["dataset"] / model_name
    figures_dir.mkdir(parents=True, exist_ok=True)

    written = render_single(payload, figures_dir, prefix="")
    logger.info(f"✓ 生成 {len(written)} 张图 -> {figures_dir}")
    for path in written:
        logger.info(f"    {path}")
    logger.info("=" * 80 + "\n")
    return figures_dir


def run_standardized_qa_task(config_path: str) -> None:
    task_config = load_task_config(config_path)
    task_dir = Path(config_path).resolve().parent

    from .open_judge import RUBRIC_JUDGE_VERSIONS
    from .protocols import SCORING_VERSIONS

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", default="experiment_config.yaml")
    parser.add_argument("--exp-dir", default=None)
    parser.add_argument(
        "--judge-version",
        choices=RUBRIC_JUDGE_VERSIONS,
        default=None,
        help="Override rubric open-judge preset version (v2 default, v1 legacy).",
    )
    parser.add_argument(
        "--scoring-version",
        type=int,
        choices=SCORING_VERSIONS,
        default=None,
        help="Override extraction/scoring version (2 current, 1 legacy).",
    )
    args = parser.parse_args()

    experiment_config = runner.load_experiment_config(args.experiment_config)
    if args.judge_version is not None:
        experiment_config["judge_version"] = args.judge_version
    if args.scoring_version is not None:
        experiment_config["scoring_version"] = args.scoring_version
    # stage 由配置驱动(predict/metric/visualize/all)。
    stage = experiment_config["stage"]
    if stage not in {"predict", "metric", "visualize", "all"}:
        raise ValueError(f"experiment_config.stage must be predict/metric/visualize/all, got {stage!r}")

    # 配置日志：同时输出到控制台和文件（清洗 model_name 中的路径分隔符，避免 FileNotFoundError）。
    from datetime import datetime
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    model_name = experiment_config["llm_config"]["model_name"]
    safe_model_name = re.sub(r'[\\/:*?"<>|]+', "_", str(model_name))
    dataset_name = task_config["dataset"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"实验_{dataset_name}_{safe_model_name}_{timestamp}.log"

    # 清除之前的 handlers，避免重复配置
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # 配置日志格式和输出
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.StreamHandler(),  # 输出到控制台
            logging.FileHandler(log_file, encoding='utf-8')  # 输出到文件
        ]
    )

    logger.info(f"日志文件: {log_file}")

    # 美化 stage 显示
    stage_display = {
        "predict": "Prediction",
        "metric": "Judge & Metrics",
        "visualize": "Visualize",
        "all": "Prediction + Judge & Metrics + Visualize"
    }

    logger.info("\n" + "=" * 80)
    logger.info(f"🚀 Starting Evaluation")
    logger.info("=" * 80)
    logger.info(f"Config: {args.experiment_config}")
    logger.info(f"Stage: {stage_display[stage]}")
    logger.info(f"Protocol: {experiment_config.get('protocol') or '(none / legacy)'}")
    logger.info("=" * 80 + "\n")

    model_name = experiment_config["llm_config"]["model_name"]
    # metric / visualize 只读已有产物，不新建空目录，也不覆盖原始预测阶段的 config.json。
    if stage in {"metric", "visualize"}:
        if args.exp_dir is None:
            target_output_dir = find_latest_experiment_dir(
                task_config["dataset"],
                model_name,
                experiment_config["results_path"],
            )
        else:
            target_output_dir = build_experiment_dir(
                task_config["dataset"],
                model_name,
                experiment_config["results_path"],
                exp_dir=args.exp_dir,
                create=False,
            )
            if not target_output_dir.is_dir():
                raise FileNotFoundError(f"Experiment directory does not exist: {target_output_dir}")
    else:
        target_output_dir = build_experiment_dir(
            task_config["dataset"],
            model_name,
            experiment_config["results_path"],
            exp_dir=args.exp_dir,
            create=True,
        )
        save_config(target_output_dir, task_config, experiment_config)

    logger.info(f"Output directory: {target_output_dir}\n")

    if stage in {"predict", "all"}:
        run_prediction_stage(task_config, experiment_config, target_output_dir)
    if stage in {"metric", "all"}:
        run_metric_stage(task_config, experiment_config, target_output_dir, task_dir=task_dir)
    if stage in {"visualize", "all"}:
        run_visualize_stage(task_config, experiment_config, target_output_dir)
