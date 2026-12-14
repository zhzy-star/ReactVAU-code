# 段错误诊断与指定 checkpoint 续训

普通 `bash ablation/run.sh` 训练已默认接入同样的 CUDA 同步、显存及分 rank 诊断，
支持从头训练和自动恢复最新 checkpoint；具体用法见 [普通入口说明](../README.md)。
下面的独立入口继续用于**指定**某个 checkpoint 的续训，不会重复安装诊断包装。

在仓库根目录、`tmux aaa` 的 shell 中运行：

```bash
bash ablation/debug/resume.sh \
  --run-dir ablation/runs/memory_sf_seed42_20261210_011206 \
  --variant wo_pemf \
  --checkpoint checkpoint-4500 \
  --cuda-sync --memory-log
```

脚本自动激活 `ReactVAU` 环境。仅恢复指定组的训练，不启动其他消融组或评测。
参数复用原来的 `train_command.json`，明确传入指定 checkpoint，不自动挑选最新目录。
保持原来的 4 GPU、数据、seed、batch size、梯度累积、学习率计划、SDPA 和量化配置。
原入口、训练代码及 `run_manifest.json` 不变；诊断实现位于子目录，不影响原入口的源码指纹。
训练产物继续保存到该组原来的 `slow/`，沿用原来的 checkpoint 保留/轮换策略。

只检查文件、原始源码/输入指纹和所有 rank 的续训状态，不启动训练：

```bash
bash ablation/debug/resume.sh \
  --run-dir ablation/runs/memory_sf_seed42_20261210_011206 \
  --variant wo_pemf --checkpoint checkpoint-4500 \
  --cuda-sync --memory-log --check-only
```

检查覆盖模型（含 projector）、LoRA 文件、DeepSpeed global step、调度器、四份优化器
分片及四份 Python/NumPy/CPU/CUDA 随机数状态。正式启动时还会验证 Trainer、DeepSpeed、
调度器均恢复到 4500，并记录 RNG 恢复事件；恢复失败直接报错，不从头训练。

## CUDA 同步与显存记录

`--cuda-sync` 在导入 torch 前设置 `CUDA_LAUNCH_BLOCKING=1`，同样传递给 torchrun
及各 rank 的新进程。它使 CUDA 调用同步执行，以减少异步错误延后暴露造成的定位偏差，
运行速度可能下降。启动输出、每个 rank 的 `worker_entry` 和 `resume_manifest.json`
都会记录实际开关状态。

`--memory-log` 在 batch、前向/反向、视觉编码、projector 等阶段记录当前/峰值 allocated、
reserved、active、inactive split、分配重试次数、OOM 次数，以及驱动报告的空闲/总显存，
单位为字节。还会记录 **每一层 SigLIP attention 的 softmax 前后**的形状、dtype 和显存，
事件名为 `siglip_softmax_call/before/after/exception`；`call` 在查询 CUDA 显存前落盘。
其他模块的 softmax 原样转发，不增加此类日志。诊断不重置显存峰值或缓存。

这两个选项均不改变视觉分批：仍然每次编码 **32 帧**，64 帧视频仍分两次编码。
不修改训练 batch size、采样帧数、attention 实现或 checkpoint。
不传这两个选项时，保留先前诊断入口的行为。

## 日志

每次启动创建独立目录，启动时打印完整路径：

```text
wo_pemf/logs/train_resume_<timestamp>.log
wo_pemf/diagnostics/resume_<timestamp>/
  resume_manifest.json
  rank<R>_pid<PID>.fault.log
  rank<R>_pid<PID>.jsonl
  torchrun/<job>/attempt_0/<rank>/stdout.log
  torchrun/<job>/attempt_0/<rank>/stderr.log
  result.json
```

`fault.log` 通过 Python faulthandler 记录 SIGSEGV 等致命信号发生时的 Python 线程栈。
每个主进程和 DataLoader worker 都使用独立文件；文件句柄在整个进程期间保持打开。
`TORCH_SHOW_CPP_STACKTRACES=1` 同时开启 PyTorch 支持的异常栈输出。
Python 3.10 faulthandler 不提供原生 C/CUDA 栈，不能保证仅凭一次记录就定位到底层库。
参考：[Python faulthandler 文档](https://docs.python.org/3.10/library/faulthandler.html)。

JSONL 用即时系统写入，包含样本 index/id/视频路径、任务、文本及图像张量形状，
以及视觉编码、memory 选择、projector、实际 LLM 输入（含截断后的 embedding、mask、
position 形状）、前向、反向和优化器步数。读取张量元数据，不拷贝 GPU 内容，
不使用随机数。默认不新增 CUDA 同步；同步/显存查询由上面的显式选项控制。
日志会增加磁盘写入及运行开销。
`global_step` 表示已完成的优化器步数；4500 后首个 batch 正在计算第 4501 步。
worker 日志表示预取的样本，实际参与计算的样本以主进程 `batch_begin.samples` 为准。

例如在另一个 shell 查看最近一次尝试的 rank 2 记录：

```bash
debug_run=$(ls -dt ablation/runs/memory_sf_seed42_20261210_011206/wo_pemf/diagnostics/resume_* | head -n 1)
tail -n 30 "$debug_run"/rank2_*.jsonl
cat "$debug_run"/rank2_*.fault.log
```

训练完成后校验最终 adapter 产物，并生成原流程使用的 `training_complete.json`。
恢复后的 memory 审计计数仅覆盖本次进程处理的样本，不包含崩溃前未写出的计数。

## 验证

下面的测试只用 CPU：验证致命信号后的栈与上下文落盘、多 worker 文件隔离、
样本信息经真实 collator/Trainer 传递且不进入模型、前向/反向结果和 RNG 不被日志修改，
以及缺少优化器分片时拒绝恢复。还验证同步开关传递、SigLIP softmax 的日志覆盖，
和 CPU/worker 中显存日志不会触发 CUDA 初始化。

```bash
source ablation/config.sh
reactvau_activate_conda
python -B -m unittest ablation.debug.test_diagnostics -v
```
