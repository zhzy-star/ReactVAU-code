# 阶段一 · Slow 重复验证分析

**下一步**可运行[阶段 1.5 和阶段 2 的再验证实验](reverify/README.md)，比较固定周期、提高阈值、Fast 分数变化及 HeadHunt 选头与 RSV 双阈值门控。

用单帧 Fast + Full Slow 的评测日志回答两个问题。连续触发时，Slow 的判断有多稳定？如果少做一部分验证，调用率和检测精度会怎样变化？

本阶段仅在 CPU 上回放已记录的分数，无需视频、模型权重、PyTorch 或 GPU。训练和评测代码保持原样。

## 运行

在仓库根目录执行。已有 NumPy、scikit-learn、Matplotlib 时可跳过安装。

```bash
python -m pip install -r verification/requirements.txt
python -m verification.analysis
```

默认从 [UCF 消融汇总](../ablation/reports/memory_ablation_ucf.csv) 的 `full` 行读取 `source`，定位生成报告时使用的那次评测。**原始 JSON 保存在评测机器上，单凭汇总 CSV 无法回放。** 默认输出到 `verification/reports/<时间戳>/`，该目录已忽略。

如果数据已迁移，或要分析 XD-Violence，请指定同一次评测中同时包含 `summary.json` 和 `video_results.json` 的目录。也可以传其中任一文件的路径。

```bash
python -m verification.analysis --input /path/to/reactvau-eval --output verification/reports/ucf_full
```

输出目录需为空或尚未创建。已有报告不会被覆盖。没有 Matplotlib 时可加 `--no-plots`，仍生成 Markdown、CSV 和 JSON。

只验证代码可使用合成数据测试，无需原始 JSON。测试会将回放结果与原评测函数逐帧展开的指标对照，并检查跳过位置的 Slow 分数无法影响策略输出。

```bash
python -m unittest discover -s verification -v
```

## 输入与校验

输入来自 [单帧 VAD 评测器](../eval_utils/vad/eval_reactvau_detection_single_frame.py) 的 `--save-video-scores` 输出。使用 `score` 触发、`binary` 评分和 `weighted` 融合。若有记忆消融标记则须为 `full`。拒绝冒烟测试、视频失败、缺失预测和不兼容的配置。

1. 逐视频根据 `paligemma_scores >= anomaly_threshold` 确定原始触发位置。核对采样、帧数、查询数、触发数以及非触发位置的原始分数。
2. 对触发位置，用未平滑的融合分数恢复 Slow 分数。设 Fast 权重为 α，则 `Slow = (query_scores - α × paligemma_scores) / (1 - α)`。原日志只保留前十条四舍五入的 `trigger_details`，仅用于交叉检查。
3. 重新计算 Full 的原始和在线 ROC-AUC、AP 以及 Fast-only 原始 ROC-AUC、AP。与 `summary.json` 对比，绝对误差超过 `1e-8` 时停止。请先检查两个文件是否对应同一次评测。

## 查看结果

先读 `report.md`，再按需打开明细。所有 CSV 和 JSON 的分数与比例均为 0 到 1，`_pp` 表示相对 Full 的百分点变化。分母为零时比例留空或记为 `null`。

| 实验 | 输出 | 主要内容 |
|---|---|---|
| 连续触发 | `runs.csv`、`run_lengths.png` | 逐视频连续段、长度分布、长度至少为 3/5/10 的段覆盖的调用比例 |
| 评分稳定性 | `stability.csv`、`slow_stability.png` | 段内非首次调用与相邻上次、段首两种参照的绝对分数差和二分类翻转 |
| 重复误报 | `cases.csv` | 每次原始触发的 GT、Fast、Slow、类别和连续同类次数 |
| 策略回放 | `replay.csv`、`tradeoff.png` | 调用率、调用节省比例、原始和在线 AUC/AP、复用风险 |
| 可复核记录 | `analysis.json` | 输入文件 SHA-256、参数、种子、汇总统计和全部策略结果 |

查询下标从 0 开始，段起止均包含在内。每个视频独立处理，一次未触发即结束当前段。非段首触发比例为 `1 - 段数 / 原始触发数`。它描述连续性，不能直接视为可节省的调用比例。

**查询诊断**使用该组末采样帧的标签，按原评测器的采样步长推算，假设采样帧均正常解码。`--slow-threshold` 默认 0.5，仅用于诊断。A、B、C、D 分别表示 Slow 确认异常、否定误报、误报、漏判。连续同类的第二次起计为重复。该分类仅涉及触发位置的 Slow 判断，不能代表最终融合模型的混淆矩阵。

**检测指标**按全测试集的原始视频帧计算。每个视频重置 EMA 与峰值保持状态，先在查询序列上因果平滑，再按原帧计分。每个窗口分别用正、负帧数加权，等价于将分数复制到全部覆盖帧，包括跨标注边界的窗口和尾部不足四帧的组。AP 使用 `average_precision_score`。

## 回放规则

| 策略 | 重新调用 Slow 的条件 | 其他候选位置 |
|---|---|---|
| `full` | 全部原始触发位置 | 无 |
| `fast` | 从不 | 直接用 Fast |
| `threshold` | Fast 达到更高阈值 | 直接用 Fast |
| `first` | 每段第一次 | 复用段首 Slow |
| `periodic` | 段首，之后每 K 次查询 | 复用上一次实际调用 |
| `random` | 段首必调，后续以概率 p 保留 | 复用上一次实际调用 |
| `delta` | 段首或 Fast 分数相对上一次实际调用的绝对变化 ≥ δ | 复用上一次实际调用 |

所有策略只允许在原始触发位置调用 Slow。复用时将**当前 Fast** 与**历史 Slow** 重新加权融合，复用不会刷新参照。随机策略按种子和视频标识独立采样，输入视频排列不影响结果。

默认 K 取 2、3、4、5、8、10。默认提高阈值的候选为 0.4、0.45、0.5、0.55、0.6、0.7、0.8、0.9，仅取高于原始阈值的项。可按以下方式调整实验网格。

```bash
python -m verification.analysis --input /path/to/reactvau-eval --periods 2 3 5 --thresholds 0.5 0.6 0.7 --retain 0.25 0.5 0.75 --deltas 0.05 0.1 0.2 --seed 42
```

读表时，`slow_rate` 以全部查询为分母，`call_reduction` 以原始 Slow 调用为分母。每个策略的 `calls + reused + skipped_to_fast` 等于原始触发数。`reuse_mean_delta` 与 `reuse_flips` 比较复用分数和被跳过位置的原始 Slow 分数。`reuse_new_fn`、`reuse_new_fp` 只统计复用导致原本正确的 Slow 判断变错的次数。这些事后诊断使用保留的日志及标注，不参与门控。

回放假设视觉记忆仍逐查询按原 Fast 分数更新，保留位置的 Slow 结果不受此前跳过调用的影响。更改 Pool 写入、降低触发阈值、引入新记忆反馈或测量端到端时延均需重新在线评测。用独立验证集选择参数，测试集只做评估。
