# Data Eval 使用指南

V3 数据飞轮：决策树评估 + 三维 shortcut 探测 + 自动修复迭代

## 快速开始

### 1. 准备数据

将待评估的数据集放到 `train_datasets/` 目录下：

```
train_datasets/
├── BigToM/
│   ├── train.parquet
│   └── synthetic.parquet
├── EmoBench/
│   └── synthetic.parquet
└── ...
```

**要求：**
- 每个数据集一个子目录
- 目录下可以有任意数量的 `.parquet` 文件，每个文件作为独立 split 评估；请只放待筛选的训练数据
- 数据必须符合标准 schema（见下文）

### 2. 配置模型

编辑 `filter/config.yaml`：

```yaml
# 要评估哪些数据集
datasets:
  - BigToM
  - EmoBench
  - FanToM

# 模型配置
models:
  strong:  # 用于 answerability 判断和 repair
    api_url: ${OPENAI_BASE_URL}
    api_key: ${OPENAI_API_KEY}
    model_name: deepseek-v4-flash
  simple:  # 用于 pass@k 评估
    api_url: ${OPENAI_BASE_URL}
    api_key: ${OPENAI_API_KEY}
    model_name: qwen3-8b

# 采样控制（可选）
sampling:
  enabled: true      # false=全量评估
  max_samples: 100   # 每个数据集最多评估多少条

# pass@k 与 shortcut 的 k（各自独立）
pass_k: 3            # 弱模型 pass@k 的 trial 次数
shortcut_k: 3        # shortcut 三维探测每维的 trial 次数

# 修复开关与迭代次数
repair_enabled: true # false=只跑单轮评估打标，不修复/不迭代/不标 unfixable
max_iter: 2          # 修复迭代上限（含第一轮）
```

### 3. 运行评估

```bash
python run_filter.py
# 或指定本地配置（所有评估和修复模块共用此配置）
python run_filter.py --config filter/config.local.yaml
```

就这么简单！程序会自动：
1. 对每个数据集执行 **filter**（决策树评估 + 修复迭代）
2. 执行 **finalize**（合并 hard+medium → datasets/<数据集>_filtered.parquet）

### 4. 查看结果

```
filter_output/
├── datasets/
│   └── BigToM_filtered.parquet      # 最终训练集（hard+medium）
├── _intermediate/
│   └── BigToM/
│       ├── split_train/
│       │   ├── sampled_input.parquet
│       │   ├── eval_iter1/
│       │   │   ├── passk.parquet
│       │   │   ├── answerability.parquet
│       │   │   ├── shortcut.parquet
│       │   │   ├── labels.parquet
│       │   │   ├── repaired.parquet
│       │   │   └── summary.json
│       │   └── eval_iter2/
│       └── filter_summary.json
└── SUMMARY_REPORT.md
```

**日志文件：** `logs/filter_{timestamp}.log`

---

## 数据 Schema

输入数据必须包含以下字段：

```python
{
  "story": str,              # 上下文/故事
  "question": str,           # 问题
  "answer": {
    "correct_answers": [str],   # 正确答案列表
    "wrong_answers": [str]      # 错误答案列表（可为空）
  },
  "meta": {                  # 可选元数据
    "id": str,               # 样本 ID（推荐）
    ...
  }
}
```

**题型判断：**
- `wrong_answers` 为空 → **开放问答**（模型输出自由文本）
- `wrong_answers` 非空 + `len(correct_answers) == 1` → **单选题**
- `wrong_answers` 非空 + `len(correct_answers) > 1` → **多选题**

---

## 评估流程

### Phase B: Pass@K 评估
- 用弱模型（simple）对每个样本做 `pass_k` 次预测（默认 3，config.yaml 可调）
- 根据通过次数分为三类（以 k=3 为例）：
  - **all_passed** (3/3) → 太简单
  - **partial** (1-2/3) → 中等难度
  - **all_failed** (0/3) → 太难或有问题

### Phase C: Answerability 判断
- 仅对 `partial` 和 `all_failed` 样本执行
- 用强模型（strong）判断样本是否可答：
  - 前提是否自洽
  - 答案是否唯一
  - 逻辑是否无误

### Phase D: Shortcut 探测
- 仅对 `partial + answerable` 样本执行
- 每维探测 `shortcut_k` 次（默认 3，config.yaml 可独立于 pass_k 调整）
- 三维探测：
  - **no_story**: 去掉 story 能否答对
  - **no_question**: 去掉 question 能否答对
  - **no_options**: 去掉选项文本（仅保留字母）能否答对
- 如果任意维度通过 ≥ majority (ceil(shortcut_k/2))，标记为 shortcut

### Phase E: 决策树标签 + 修复
根据上述结果打标签：
- **easy** (all_passed) → 修复：增加难度
- **hard** (all_failed + answerable) → **保留**
- **medium** (partial + answerable + not shortcut) → **保留**
- **shortcut** (partial + answerable + is_shortcut) → 修复：消除 shortcut
- **bad** (unanswerable) → 修复：修正逻辑错误
- **unfixable** (max_iter 后仍未修复) → 丢弃

bad 的细分原因（`label_error` / `ambiguous` / `contradictory_premise` / `missing_info`，
解析失败归入 `unknown`）会按原因统计到 `summary.json` 的 `bad_reason_counts`，
并在 `SUMMARY_REPORT.md` 的「bad 细分原因」段展示，方便定位是什么导致了 bad。

**修复开关 `repair_enabled`：**
- `true`（默认）：修复后的样本进入下一轮迭代，直到达到 `max_iter` 上限或无新样本需要修复。
- `false`：只跑单轮评估打标（pass@k + answerability + shortcut），不修复、不迭代、不标 unfixable。

### Finalize: 合并训练集
收集所有轮次中标记为 `hard` 和 `medium` 的样本，合并为最终训练集。

---

## 配置说明

### 固定参数（硬编码，无需配置）
- `shortcut_threshold = "majority"` - ceil(k/2)
- `shortcut_dimensions = [no_story, no_question, no_options]`
- `skip_answerability_on_all_passed = true` - all_passed 直接判 easy
- `repair_enabled_types = [unanswerable, easy, shortcut]`

### 可调参数（config.yaml）
- `datasets` - 数据集列表
- `models.strong` / `models.simple` - 模型配置
- `paths.input_root` / `paths.output_root` - 路径
- `sampling.enabled` / `sampling.max_samples` - 采样控制
- `pass_k` - pass@k 的 k 值（默认 3）
- `shortcut_k` - shortcut 探测的 k 值，独立于 pass_k（默认 3）
- `repair_enabled` - 修复总开关；false=只跑单轮评估打标（默认 true）
- `max_iter` - 修复迭代上限

---

## 常见问题

### Q: 为什么我的数据集被跳过？
A: 检查 `train_datasets/{dataset}/` 下是否有 `.parquet` 文件。

### Q: 如何只评估部分数据集？
A: 修改 `config.yaml` 中的 `datasets` 列表。

### Q: 如何关闭采样？
A: 设置 `sampling.enabled: false`。

### Q: 修复迭代太慢怎么办？
A: 减少 `max_iter`，或开启采样减少样本数。

### Q: 我只想评估打标、不想修复怎么办？
A: 设置 `repair_enabled: false`，流水线只跑单轮评估（pass@k + answerability + shortcut），不修复、不迭代、不标 unfixable。

### Q: 怎么知道一条数据为什么被判 bad？
A: 看 `eval_iter{N}/summary.json` 的 `bad_reason_counts`（按 label_error / ambiguous / contradictory_premise / missing_info / unknown 统计），或 `SUMMARY_REPORT.md` 的「bad 细分原因」段；单条原因在 `labels.parquet` 的 `answerability_label` 列。

### Q: pass@k 和 shortcut 的 k 能分开调吗？
A: 能。`pass_k` 控制 Phase B 的 pass@k，`shortcut_k` 控制 Phase D 三维探测，两者互相独立。

### Q: 如何查看详细日志？
A: 查看 `logs/filter_{timestamp}.log` 文件。

---

## 设计文档

完整设计见：
- [评估流程可视化](./OVERVIEW.md)
- [评估模块说明](./eval/README.md)
- [修复模块说明](./repair/README.md)
