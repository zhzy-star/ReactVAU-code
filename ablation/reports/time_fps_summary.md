# ablation 已有日志的时间与 FPS 汇总

生成时间：2026-12-13T08:14:03.024638+00:00。仅分析已有日志，不运行模型。

- **eval_time**：summary.elapsed_time_sec=max(rank elapsed)，4卡并行处理墙钟时间；包含视频读取、视觉编码和推理，排除模型加载、最终全局指标计算及结果保存。
- **eval_original_fps**：total_frames / eval_processing_wall_sec；原视频时间线的帧覆盖吞吐量，含采样后分数扩展，非逐原帧独立推理。
- **eval_sampled_fps**：total_segments / eval_processing_wall_sec；实际采样帧口径的吞吐量。
- **slow_time**：sf_inference_avg_ms为Slow评分调用平均耗时；sf_trigger_avg_ms还包括RT编码、提示准备和Pool更新等触发流程。
- **slow_fps**：实际触发RT当前帧呈现数 / (total_triggers × 平均毫秒数 / 1000)；跨rank组件累计计时口径，非4卡墙钟吞吐量，也非独立单卡基准。wo_current无RT当前输入，记为null。
- **slow_rounding**：Slow总计时由保存到0.1ms的平均耗时推算；time.time计时未显式CUDA同步，属于日志计时估计。
- **training**：正式wo_pemf采用首次运行0→4500加最后一次成功续训4500→12144的拼接耗时，排除失败和回滚重算；其余采用已有日志。selected_training_time_sec为报告采用值；原始Trainer及全部尝试累计值保留。训练实际帧数未记录，训练FPS不可可靠计算。
- **smoke**：smoke实验仅验证接口，不能当作正式benchmark。
- **selection**：CSV/JSON包含所有已有attempt并标注latest_attempt；Markdown只列最新attempt，失败重试保留missing_summary。

## 正式实验

### Eval 与 Slow 推理

| Run | 分组 | 数据集 | 状态 | Eval耗时 | 原帧FPS | 采样FPS | Slow推理ms/次 | Slow全触发ms/次 | Slow组件FPS |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| memory_sf_seed42_20261210_011206 | full | ucf-crime | complete | 03:03:34 | 100.95 | 14.43 | 788.90 | 884.40 | 5.06 |
| memory_sf_seed42_20261210_011206 | full | xd-violence | no_evaluation_result | — | — | — | — | — | — |
| memory_sf_seed42_20261210_011206 | wo_pemf | ucf-crime | complete | 02:47:25 | 110.69 | 15.83 | 610.70 | 696.70 | 6.54 |
| memory_sf_seed42_20261210_011206 | wo_pemf | xd-violence | no_evaluation_result | — | — | — | — | — | — |
| memory_sf_seed42_20261210_011206 | wo_sftw | ucf-crime | complete | 02:47:34 | 110.58 | 15.81 | 600.30 | 673.60 | 6.65 |
| memory_sf_seed42_20261210_011206 | wo_sftw | xd-violence | no_evaluation_result | — | — | — | — | — | — |
| memory_sf_seed42_20261210_011206 | wo_pool | ucf-crime | no_evaluation_result | — | — | — | — | — | — |
| memory_sf_seed42_20261210_011206 | wo_pool | xd-violence | no_evaluation_result | — | — | — | — | — | — |
| memory_sf_seed42_20261210_011206 | wo_current | ucf-crime | no_evaluation_result | — | — | — | — | — | — |
| memory_sf_seed42_20261210_011206 | wo_current | xd-violence | no_evaluation_result | — | — | — | — | — | — |

### Slow 训练

| Run | 分组 | 状态 | 最后一次Trainer耗时 | 采用的训练耗时 |
|---|---|---|---:|---:|
| memory_sf_seed42_20261210_011206 | full | finished_trainer | 20:11:29 | 20:11:29 |
| memory_sf_seed42_20261210_011206 | wo_pemf | finished_trainer | 17:04:11 | 24:46:14 |
| memory_sf_seed42_20261210_011206 | wo_sftw | finished_trainer | 14:45:21 | 14:45:21 |
| memory_sf_seed42_20261210_011206 | wo_pool | unfinished_with_progress | — | 03:04:53 |
| memory_sf_seed42_20261210_011206 | wo_current | no_training_result | — | — |

## 冒烟实验（仅供调试）

### Eval 与 Slow 推理

| Run | 分组 | 数据集 | 状态 | Eval耗时 | 原帧FPS | 采样FPS | Slow推理ms/次 | Slow全触发ms/次 | Slow组件FPS |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| smoke_20261210_4gpu | full | ucf-crime | complete | 00:00:16 | 9.74 | 9.74 | 524.80 | 620.60 | 7.62 |
| smoke_20261210_4gpu | full | xd-violence | complete | 00:00:16 | 9.94 | 9.94 | 525.40 | 615.60 | 7.61 |
| smoke_20261210_4gpu | wo_pemf | ucf-crime | complete | 00:00:17 | 9.13 | 9.13 | 521.70 | 618.90 | 7.67 |
| smoke_20261210_4gpu | wo_pemf | xd-violence | complete | 00:00:16 | 9.54 | 9.54 | 521.10 | 617.00 | 7.68 |
| smoke_20261210_4gpu | wo_sftw | ucf-crime | complete | 00:00:14 | 11.05 | 11.05 | 418.60 | 502.40 | 9.56 |
| smoke_20261210_4gpu | wo_sftw | xd-violence | complete | 00:00:14 | 10.89 | 10.89 | 418.70 | 503.30 | 9.55 |
| smoke_20261210_4gpu | wo_pool | ucf-crime | complete | 00:00:16 | 9.53 | 9.53 | 498.10 | 590.70 | 8.03 |
| smoke_20261210_4gpu | wo_pool | xd-violence | complete | 00:00:15 | 10.72 | 10.72 | 491.20 | 572.50 | 8.14 |
| smoke_20261210_4gpu | wo_current | ucf-crime | complete | 00:00:09 | 16.79 | 16.79 | 215.60 | 228.20 | — |
| smoke_20261210_4gpu | wo_current | xd-violence | complete | 00:00:08 | 19.36 | 19.36 | 212.00 | 223.00 | — |

### Slow 训练

| Run | 分组 | 状态 | 最后一次Trainer耗时 | 采用的训练耗时 |
|---|---|---|---:|---:|
| smoke_20261210_4gpu | full | finished_trainer | 00:00:14 | 00:00:14 |
| smoke_20261210_4gpu | wo_pemf | finished_trainer | 00:00:37 | 00:00:37 |
| smoke_20261210_4gpu | wo_sftw | finished_trainer | 00:00:11 | 00:00:11 |
| smoke_20261210_4gpu | wo_pool | finished_trainer | 00:00:13 | 00:00:13 |
| smoke_20261210_4gpu | wo_current | finished_trainer | 00:00:26 | 00:00:26 |
| smoke_run_diagnostics_20261213 | wo_pemf | finished_trainer | 00:01:02 | 00:01:02 |
| smoke_run_diagnostics_20261213 | wo_pool | finished_trainer | 00:00:23 | 00:00:23 |

正式 wo_pemf 按一次完整流程拼接：首次运行 step 0→4500 的 07:42:03 + 最后成功续训 step 4500→12144 的 17:04:11.1945 = 约 24:46:14（89,174.1945 秒，约 24.77 小时）。排除首次运行 step 4500 后被回滚的部分及失败续训。首段来自秒级进度条，因此总耗时为近似值。全部尝试累计耗时另保留在 JSON/CSV 的 logged_active_time_sec 字段。
正式 wo_pool 尚未完成，进度随运行更新；本报告是生成时快照。
训练实际帧总数没有记录，因此训练 FPS 留空；不能用每视频最多 64 帧当作实际帧数。

具体源文件、原始数值与每次训练记录见 time_fps_summary.json。
