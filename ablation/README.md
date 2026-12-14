# Single-frame 记忆消融：重训 Slow，只评测 VAD

本目录包含独立入口、配置及实验产物。Fast 沿用已完成的 single-frame
训练结果，训练用 PG 缓存只读复用；各组从同一个 StreamForest 初始基座独立
微调 Slow。默认每次训练和评测都使用 4 GPU，五组按顺序运行，不同时抢占 GPU。
普通运行不会自动生成数据、训练 Fast、重新预计算 PG；冒烟测试需要显式传入 `--smoke`。

## 分组与语义

| variant | PEMF | SFTW | Pool | 当前感知 |
| --- | --- | --- | --- | --- |
| `full` | ✓ | ✓ | ✓ | ✓ |
| `wo_pemf` | — | ✓ | ✓ | ✓ |
| `wo_sftw` | ✓ | — | ✓ | ✓ |
| `wo_pool` | ✓ | ✓ | — | ✓ |
| `wo_current` | ✓ | ✓ | ✓ | — |

PEMF/SFTW 消融屏蔽给 Slow 的读取 token，仍维护 Now → SFTW → PEMF
的迁移过程，避免同时破坏其他分支。其余分支不重新分配 token 预算。
`wo_pool` 停止 Pool 写入、视觉读取及提示词中的 Pool 统计文本，保留 APS。
因此它衡量整个 Pool 分支，包括视觉与统计文本两种信息，而不是仅视觉 token。
其他组保留原有 Pool 提示词和 PG 当前分数文本。

Fast 输入保持 single-frame：4 FPS 采样，每 4 帧一组，取末帧作为 384×384
输入，729 个视觉 token。Slow 沿用现有训练及 VAD 协议：训练当前分支为单帧
Now，VAD 触发后为四帧 RT-Anomaly。single-frame 指 Fast 输入，不会把已有
Slow 的 RT-Anomaly 偷换为单帧。`wo_current` 训练去掉 Now，评测去掉
RT-Anomaly/Now，并关闭密集编码；当前帧仍参与历史记忆更新。

该训练/评测密度差异来自原管线，本实验保持它；不能宣称新增了 RT-Anomaly
训练。`wo_current` 也不能解释为单纯的 RT→Now 实验。

空历史时 `wo_current` 返回 `[1, 0, hidden_size]`，由已有 LLM 输入准备路径
将图像占位符替换为零长度视觉序列，保留文本查询；不回退到 Now、不补零图像、
不丢弃样本。每个 rank 保存实际分支 token 数、非空读取次数和空输入次数。
PEMF/SFTW 的中间计算仍保留，耗时不能当成完全删除缓存模块后的端到端收益。

## 固定输入

`config.sh` 加载现有 `scripts/config/paths_single_frame.sh`，再加载可选的
`ablation/config.local.sh`。默认明确绑定仓库中已有的参考训练产物：

- Fast：`ckpt/paligemma2-3b-vad-lora-384-combined-binary_single_frame/20261203_232922_25963/training_20261204_093353_392230`
- PG：`eval_results/single_frame_pipeline/20261204_185300_150269/pg_scores_hivau_train_single_frame.json`
- Slow 初始化：`STREAMFOREST_MODEL_BASE`，不使用之前完成微调的 Slow。
- 训练：HIVAU `merge_instruction_train_final.json`，保留现有 Stage-2 任务配方。

可以通过环境变量或 `config.local.sh` 覆盖，例如：

```bash
export FAST_ADAPTER=/path/to/completed/single_frame_fast
export PG_CACHE=/path/to/matching/pg_scores_hivau_train_single_frame.json
export HIVAU_ROOT=/path/to/HIVAU-70k
export STREAMFOREST_MODEL_BASE=/path/to/StreamForest-Qwen2-7B_Siglip
```

运行前检查缓存的 single-frame 元数据、Fast adapter 对应关系、分数有效性及
训练视频覆盖率。缺失缓存时直接报错，不静默以 0 分替代。缓存 SHA256、训练
标注 SHA256、Fast adapter 权重及配置 SHA256、Fast 视觉权重及基座配置 SHA256、
Slow 基座配置 SHA256、相关源码 SHA256 写入 run manifest。评测阶段也核对模型
指纹。基座目录中的其余模型权重应保持只读，不得在实验中替换。
训练 PG 缓存只包含训练视频；测试 PG 按现有 VAD 评测器重新计算，不混用缓存。

## 命令

只生成并打印运行计划，不加载模型、不检查 GPU、不写产物：

```bash
bash ablation/run.sh --dry-run
```

完整运行五组训练及两个 VAD 数据集：

```bash
bash ablation/run.sh --stage all
```

只训练，指定实验目录：

```bash
bash ablation/run.sh --stage train --run-dir ablation/runs/memory_sf_seed42
```

训练完成后评测，不进行额外训练：

```bash
bash ablation/run.sh --stage eval --run-dir ablation/runs/memory_sf_seed42
```

选择部分组或数据集：

```bash
bash ablation/run.sh --stage all --variants full wo_pool --datasets ucf-crime
```

显式恢复同一实验：

```bash
bash ablation/run.sh --stage all --resume --run-dir ablation/runs/memory_sf_seed42
```

`--resume` 会核对配置、输入及源码，并使用现有训练器的 checkpoint 恢复；
已经写入完成标记的训练会跳过。VAD 评测每次使用新的 attempt 目录，不接续
中断的预测。禁止默认覆盖已有 run，禁止换组后复用同一个 Slow 输出目录。
若训练在第一个 checkpoint 保存前失败，恢复时从相同初始基座重新开始该组。

普通训练现在默认使用之前 `wo_pemf` 成功续训时的 CUDA 同步与诊断：
`CUDA_LAUNCH_BLOCKING=1`、Python 致命信号栈、分 rank 样本/前后向记录、显存统计，
以及每层 SigLIP softmax 前后的记录。视觉编码仍每批 32 帧，训练参数不变。
同步和日志会增加耗时及磁盘占用；需要关闭时可分别传 `--no-cuda-sync`、
`--no-memory-log`，关闭显存记录仍保留样本与调用阶段日志。
这些设置是诊断与规避手段，不能据此宣称段错误根因已解决。

每次实际训练保存 `<variant>/diagnostics/train_<时间>/runtime_manifest.json`，记录
实际命令、环境、源码指纹及恢复状态，并保存各 rank/worker 的 `*.fault.log`、
`*.jsonl` 和 torchrun stdout/stderr。训练总日志仍为 `<variant>/logs/train.log`。
从 checkpoint 恢复前检查模型/projector、所有 rank 的优化器及 RNG，恢复后检查
Trainer、DeepSpeed、调度器步数。普通训练自动恢复本组最新 checkpoint。

已有实验允许原版 `run.py`、`train.py` 到本次诊断集成版的精确指纹迁移，原始
`run_manifest.json` 保持原样，迁移文件名记入 runtime manifest。其余源码、训练
配置与输入指纹仍严格核对；额外改动必须使用新实验目录。

例如恢复当前中断的 `wo_pool`，训练结束后继续 UCF 评测：

```bash
bash ablation/run.sh --stage all --variants wo_pool --datasets ucf-crime \
  --run-dir ablation/runs/memory_sf_seed42_20261210_011206 --resume
```

仅重新汇总：

```bash
bash ablation/run.sh --stage summarize --run-dir ablation/runs/memory_sf_seed42
```

## 训练与评测口径

- 4 GPU，训练单卡 batch=1，梯度累积=2，有效 batch=8。
  现有 PG collator 只支持每卡一个视频，入口拒绝增大单卡训练 batch。
- 默认 seed=42、1 epoch；可设置 `ABLAT_SEED`、`NUM_TRAIN_EPOCHS`、
  `MAX_STEPS`、`GRAD_ACCUM`。不同 seed 使用不同 run 目录。
- QLoRA 4bit、LoRA r=64/alpha=16、学习率 1e-5、上下文 8192、最多 64
  个训练采样帧、`dynamic_fps1`，与现有 single-frame Slow 训练保持一致。
- 只训练 projector 和语言模型 LoRA，输出 trainable non-LoRA 参数及 projector，
  冻结的 4bit 基座不写入最终 BF16 评测权重。统一使用训练完成后的最终 adapter。
- VAD 每卡加载完整 Fast+Slow，按视频分片，rank 0 合并帧分数后计算全局指标。
- UCF 触发阈值 0.3486，XD 0.4073，Pool 阈值 0.6，PG 融合权重 0.4，
  因果平滑 alpha=0.6/beta=0.95；所有组相同，不按组重新调参。
- 默认 VAD `DETERMINISTIC=true`，`PALIGEMMA_BATCH_SIZE=1`；它不保证训练
  全部 CUDA 算子逐位确定。训练种子在模型初始化之前设置。
- 汇总保留 raw、因果平滑及 PG-only 指标。非因果 Gaussian 平滑不作为主结果。
  指标数值保持评测器原始单位，不自动乘 100；delta 也是同单位差值。
- 两个 VAD 数据集作为测试集使用，不据此选择 checkpoint 或调消融组参数。

## 产物

```text
ablation/runs/<run>/
  run_manifest.json
  full/                         # 其余四组同结构
    train_data.yaml
    train_command.json
    slow/                       # adapters、最终 projector、训练 checkpoint
      memory_ablation.json
      training_complete.json
    tensorboard/
    train_audit/memory_rank<N>.json
    logs/
    vad/<dataset>/<attempt>/
      command.json
      audit/memory_rank<N>.json
      reactvau-.../             # summary.json、video_results.json、逐 rank 日志
  reports/
    vad_comparison.json
    vad_comparison.csv
```

汇总以每组/数据集最新 attempt 为准，失败重试不会被旧成功结果掩盖；有失败视频、
缺失 rank 审计或未完成的尝试会明确标记。Full 完整结果存在时，计算性能 delta
及查询/触发总数是否一致。分支可用比例统计实际 Slow 读取时、屏蔽前的分支
非空情况，不代表所有视频秒；是否真正送入 Slow 请查看 retained_tokens。
若未来实现逐查询 PG 缓存，还应逐位置比较触发序列；当前汇总只核对计数。

## 显式运行 4 GPU 冒烟测试

只验证普通训练入口的同步、诊断、模型更新及 checkpoint 保存：

```bash
bash ablation/run.sh --stage train --smoke --variants wo_pool wo_pemf
```

此模式通过正式训练路径运行，每组 2 个优化器步，使用 16 个真实长视频，保留
64 帧上限、4 个 DataLoader worker、4 GPU、batch=1 和梯度累积=2，独立输出到
`ablation/runs/smoke_run_<时间>/`。检查各 rank 的有限 loss、LoRA/projector 更新、
参数同步、64 帧输入、softmax 日志及空的崩溃栈文件，汇总为 `smoke_report.json`。
冒烟 fixture 与权重只用于验证；`--smoke` 拒绝复用正式实验目录。

需要原有五组训练及 VAD 综合冒烟时运行：

```bash
bash ablation/smoke.sh
```

冒烟入口和正式 `run.sh` 分开，产物存入 `ablation/runs/smoke_<时间>/`。
它依次执行四卡记忆检查、五组各 2 个优化器步的真实 Slow 训练，然后加载各组
刚保存的 adapter，在 UCF/XD 两种标注格式上分别运行四卡 VAD。
训练选取 16 个可读取的真实训练视频，复用原 single-frame PG 缓存，检查 loss
有限、LoRA/projector 确实更新、四个 rank 的参数指纹完全一致。

VAD 使用短的合成视频，强制触发 Slow 和 Pool，以覆盖长期记忆、短期记忆、
Pool、密集 RT 以及 `wo_current` 的空历史输入。测试检查各分支实际输出 token、
每卡分片、全局帧分数合并、无失败视频，以及各组 PG 分数一致。
测试阈值和输入用于接口覆盖，产生的指标不能用作正式 benchmark 结果。
冒烟权重带独立标记，正式评测入口拒绝将其用作正式实验权重。

同一冒烟目录重试时，可指定 `--run-dir ablation/runs/smoke_<时间>`；已经通过
训练检查的组会复核并复用。最终结论与逐项记录在 `smoke_report.json`。
