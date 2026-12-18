# 什么时候需要再次调用 Slow？

沿用[阶段一](../README.md)的单帧 Full 日志和因果回放。研究问题是，在相近的 Slow 调用率下，Fast 内部特征能否比提高触发阈值、定期复验或 Fast 分数变化更早发现旧判断失效。

[UCF 阶段一报告](../../docs/report.md)里，相邻 Slow 判断翻转率为 3.601%，相对段首为 20.630%。提高 Fast 阈值到 0.55 已能以 14.967% 的调用率取得 88.754% 的 Online AUC。新方法要和这个对照一起比较。这里的 Full 是单帧记忆消融基线，Online AUC 为 88.882%，与四帧实验分开报告。

## 只有原始日志时先跑 CPU

在仓库根目录运行。输入目录必须来自同一次 Full 评测，包含 `summary.json` 和 `video_results.json`。默认沿用阶段一 CSV 记录的路径，数据迁移后传 `--input`。汇总表和报告无法恢复逐查询分数。

```bash
python -m pip install -r verification/requirements.txt
python -m verification.reverify --input /path/to/full
python -m verification.reverify --input /path/to/full --pilot-split
```

第一条实验命令在所有视频做诊断，先核对 Full、新增漏报及不同间隔的翻转率。第二条模拟按预算锁定参数。两条均无需 GPU、视频或模型。结果默认保存到 `verification/reports/reverify_<时间戳>/`，也可用 `--output` 指定空目录。加 `--no-plots` 可跳过绘图。

## 在模型环境中提取 Fast 特征

使用原 ReactVAU 单帧评测环境和权重。只加载 Fast，单进程单卡即可，不启动训练或 Slow 推理。`--videos` 指向直接存放 MP4 的目录。每组末采样帧与原评测器一致，只处理原始 Fast 触发位置。

```bash
python -m verification.reverify.extract --input /path/to/full \
  --videos /path/to/videos/ucf-crime/videos/test \
  --output verification/features/full

python -m verification.reverify --input /path/to/full \
  --features verification/features/full --pilot-split
```

模型、LoRA、视觉权重路径默认读自日志，迁移后可用 `--model`、`--lora`、`--vision` 覆盖。沿用原 batch size 和确定性设置。日志未记录注意力后端时采用消融脚本的 `sdpa`，可用 `--attn` 指定。重算的 Fast 分数与原值绝对误差超过 `--score-atol`（默认 0.01）会停止。先检查视频、解码、权重和推理配置。中断后请换空目录重跑。

在语言模型各层 `self_attn.o_proj` 之前截取最后一个提示 token 的多头输出 AV，不保存完整注意力矩阵。缓存按视频存放 float16 数组，形状为 `[触发次数, 层数 × 每层头数, 头维度]`，行按查询顺序排列。估算字节数为四个维度的乘积乘 2。所有视频写完才生成 `manifest.json`，绑定两份输入日志的 SHA-256。

## 划分与预算

单份日志的 `--pilot-split` 按视频键和 `--split-seed 42` 的哈希排序，前 20% 选头，接着 20% 调预算，剩余视频评估。CPU 对照也留出第一组，便于和选头实验比较。**预实验只能用于探索，不能与全测试集数字直接比较。** 各评估集合需包含正负帧，校准集还需有两种触发标签，以及至少一个同时含翻转和稳定样本的间隔。

正式实验应准备按视频独立的校准集、验证集、测试集。用同一模型和协议分别生成 Full 日志，再分别提取特征。脚本检查视频键和名称重叠、输入指纹、特征布局和主要评测配置。若同一源视频被切成不同文件，划分时仍须将它们分到同一组。

```bash
python -m verification.reverify \
  --calibration /logs/cal --calibration-features /cache/cal \
  --validation /logs/val --validation-features /cache/val \
  --input /logs/test --features /cache/test \
  --top-k 8 --seeds 42 43 44 --budgets .05 .10 .15 .20 .25
```

只跑 CPU 对照时传 `--input` 和 `--validation` 即可。无验证集时只输出诊断网格。使用特征必须提供独立校准集及缓存，或显式开启预实验。

每个策略族按验证集调用率选不超过预算且最靠近预算的配置。随机保留和随机头取多种子平均调用率，保留所有种子，不按精度挑种子。测试只回放锁定的配置和 Full、Fast、First。`budgets.csv` 中 `runs=0` 表示该网格下预算不可达。**预算约束只施加在验证集**，对比时检查真实测试调用率和种子标准差，不能把同一预算下的结果当成完全相同的调用次数。

## 实验定义

段内间隔按查询数计。每次未触发或切换视频都会清空参照。复用时融合当前 Fast 和上次真实调用的 Slow，复用本身不会更新时间或参照特征。只允许删减原始调用，门控没有权限读取被跳过位置的 Slow 结果。GT 和被跳过的 Slow 用于校准或事后评估。

| 策略 | 复验规则或对照目的 |
|---|---|
| `full / fast / first / periodic / random / threshold / delta` | 沿用[阶段一的规则](../README.md#回放规则)，包括直接回退 Fast 的提高阈值对照 |
| `asymmetric` | 按上次真实 Slow 的正常、异常判定分别设置周期。参数顺序为正常 K、异常 K，同时测试反向组合 |
| `hybrid` | 低于更高阈值时回退 Fast 并断段，剩余位置按 Fast 分数变化复验 |
| `fixed_fast / rsv_fast` | 只看 Fast 分数绝对变化，对照固定阈值和自适应双阈值 |
| `fixed_verification / rsv_verification` | 使用相同的复验敏感头，对照固定和自适应门控 |
| `rsv_anomaly / rsv_random` | 保持门控和头数不变，换成擅长异常分类的头或随机头 |

**HeadHunt 选头思路。** 在校准集同段内按 `--lags` 配对。逐头计算 AV 余弦距离，目标是两端 Slow 判断是否翻转。每个有效间隔对翻转和稳定样本等权计算相关系数，跨间隔取均值减 0.5 倍标准差，选最高 K 个头。异常分类对照用末采样帧 GT 的类间均值平方距离除以两类类内方差迹之和。翻转是旧判断可能失效的代理信号，最终收益看检测指标。

**RSV 参考状态思路。** 二分类日志没有多 token 历史回答，这里使用所选头相对上次真实验证的平均余弦距离 `d`，没有复现原论文 ADD。每次真实调用后首次比较只看 `d ≥ τ`。之后以这次调用以来此前距离的最小值 `m` 为基准，同时满足 `d − m ≥ τ` 和 `d ≥ ratio × (m + 1e-8)` 时复验。`--ratio` 默认 2.5，`--thresholds` 调整 AV 的绝对阈值网格。`fixed_*` 只看绝对阈值。`fixed_*` 和 `rsv_*` 均在距上次调用达到 `--max-age`（默认 10）时强制复验。

## 看结果

- `report.md` 汇总策略、调用率、帧级 Online AUC/AP 和事件指标。`manifest.json` 记录参数、输入指纹、视频划分和入选头。`heads.csv` 和 `heads.png` 给出校准集排名依据，层与头均从 0 编号。
- `lags.csv` 和 `lag.png` 统计同一连续触发段内所有合法配对。分方向翻转率按起点判定分别计算。端点一致时中间仍可能有过翻转。
- `validation.csv` 是验证网格，`budgets.csv` 汇总锁定后的测试结果。`policies.csv` 保留每次评估明细，`setting` 包含完整参数。比例为 0 到 1，`_pp` 为相对 Full 的百分点变化，空值表示无样本。
- `--slow-threshold` 默认 0.5，用于 Slow 判断。`--alarm-threshold` 默认 0.5，用于在线平滑后的报警。事件按闭区间合并重叠标注，以组末采样帧为决策时间，事件内至少一次报警即检出。无查询的事件计为漏检。短事件默认不超过 5 秒，可用 `--short-seconds` 修改。延迟只对检出事件计算，须结合召回率一起看。
- `new_fn/fp` 统计相对 Full 新增的在线查询错误，包含平滑传播。`skip_new_fn/fp` 只看跳过原始调用的位置，包含直接使用 Fast 的情况。`max_wrong_reuse` 是连续复用且在线判断错误的最长查询数。`reuse_new_fn/fp` 延续阶段一的 Slow 判断口径。

回放固定原始视觉记忆及真实调用分数，只估计调用量和检测代价。事件延迟按视频时间计算。在线加速、显存和端到端延迟仍需在真实逐查询推理中实测。合成数据测试可运行 `python -m unittest discover -s verification -v`。
