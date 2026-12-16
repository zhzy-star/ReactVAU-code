# ReactVAU 视频异常检测复现与论文对比

[下载同表 Excel](ReactVAU_VAD_comparison.xlsx) · [论文正文](https://arxiv.org/pdf/2609.07941v2) · [补充材料](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf)

VAD 主结果和论文消融按实验分组。图 4 的论文值按坐标读取，回放结果使用已保存的预测。原论文未做的单帧微调与记忆分支消融单列。UCF-Crime 共 290 个视频，1,111,808 帧。在线平滑采用项目实现，逐查询执行后扩展至原帧，α = 0.6，β = 0.95。论文补充材料按逐帧平滑描述，结果差值仅作数值对照。差值为复现减论文，按未舍入数值计算。

| 我们复现的结果 | 原论文结果 | 数据集 | 项目 | 实验配置 | 指标 | 差值（百分点） | 说明 | 论文出处 |
|---:|---:|---|---|---|---|---:|---|---|
| 89.062% | 88.44% | UCF-Crime | 主结果 | 四帧网格 · 完整模型 | 在线 ROC-AUC | +0.622 | 290 个视频，1,111,808 帧。项目先按查询平滑，再扩展到帧。补充材料描述为按帧平滑，差值仅供参考。 | [表 1、4、5](https://arxiv.org/pdf/2609.07941v2#page=10) |
| 86.373% | 85.37% | UCF-Crime | 主结果 | 四帧网格 · 仅 Fast 微调 | 在线 ROC-AUC | +1.003 | 独立 Fast 的逐查询分数按项目在线平滑复算。原日志只给原始和高斯平滑指标。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 2.689 | 3.07 | UCF-Crime | 主结果 | 完整模型相对仅 Fast | AUC 增幅（百分点） | -0.381 | 由两行在线 AUC 相减。复现提高 2.689 个百分点，论文提高 3.07 个百分点。 | [表 4 推算](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 88.50% | XD-Violence | 主结果 | 四帧网格 · 完整模型 | 在线 AP | — | 未找到全量评测结果。小样本调试记录不计入正式结果。 | [表 1](https://arxiv.org/pdf/2609.07941v2#page=10) |
| 无全量结果 | 95.25% | XD-Violence | 主结果 | 四帧网格 · 完整模型 | 在线 ROC-AUC | — | 未找到全量评测结果。小样本调试记录不计入正式结果。 | [表 1](https://arxiv.org/pdf/2609.07941v2#page=10) |
| 无全量结果 | 79.55% | XD-Violence | 主结果 | 四帧网格 · 仅 Fast 微调 | 在线 AP | — | 未找到全量评测结果。小样本调试记录不计入正式结果。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 91.18% | XD-Violence | 主结果 | 四帧网格 · 仅 Fast 微调 | 在线 ROC-AUC | — | 未找到全量评测结果。小样本调试记录不计入正式结果。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 74.42% | UCF-Crime | SGF 输入 | 单帧 · 零样本 | 在线 ROC-AUC | — | PaliGemma2 未做异常检测微调。本地单帧微调结果另列。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 53.71% / 79.71% | XD-Violence | SGF 输入 | 单帧 · 零样本 | 在线 AP / ROC-AUC | — | PaliGemma2 未做异常检测微调。XD 未做全量评测。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 69.45% | UCF-Crime | SGF 输入 | 四帧网格 · 零样本 | 在线 ROC-AUC | — | 仅把四帧拼成 2×2 网格，不微调。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 43.42% / 75.44% | XD-Violence | SGF 输入 | 四帧网格 · 零样本 | 在线 AP / ROC-AUC | — | 仅把四帧拼成 2×2 网格，不微调。XD 未做全量评测。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 86.373% | 85.37% | UCF-Crime | SGF 输入 | 四帧网格 · 微调 | 在线 ROC-AUC | +1.003 | 对网格输入做异常检测微调。本地按独立 Fast 逐查询分数复算。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 79.55% / 91.18% | XD-Violence | SGF 输入 | 四帧网格 · 微调 | 在线 AP / ROC-AUC | — | 对网格输入做异常检测微调。XD 未做全量评测。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 78.09% | UCF-Crime | 架构递进 | ① StreamForest 零样本 | 在线 ROC-AUC | — | 单独使用原始 StreamForest，作为流式基线。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 49.24% / 81.94% | XD-Violence | 架构递进 | ① StreamForest 零样本 | 在线 AP / ROC-AUC | — | 单独使用原始 StreamForest，作为流式基线。XD 未做全量评测。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 85.26% | UCF-Crime | 架构递进 | ② StreamForest 微调 | 在线 ROC-AUC | — | 单独使用经指令微调的 StreamForest。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 75.92% / 92.82% | XD-Violence | 架构递进 | ② StreamForest 微调 | 在线 AP / ROC-AUC | — | 单独使用经指令微调的 StreamForest。XD 未做全量评测。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 85.66% | UCF-Crime | 架构递进 | ③ 双模块 · 仅微调 Fast | 在线 ROC-AUC | — | 引入按需触发的 Slow，只有 Fast 经过微调。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 80.59% / 91.34% | XD-Violence | 架构递进 | ③ 双模块 · 仅微调 Fast | 在线 AP / ROC-AUC | — | 引入按需触发的 Slow，只有 Fast 经过微调。XD 未做全量评测。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 87.17% | UCF-Crime | 架构递进 | ④ 双模块微调 · 无 AAPM | 在线 ROC-AUC | — | Fast 与 Slow 都微调，未加入异常感知持久记忆。本地去单一分支的实验与此不同。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 86.90% / 94.16% | XD-Violence | 架构递进 | ④ 双模块微调 · 无 AAPM | 在线 AP / ROC-AUC | — | Fast 与 Slow 都微调，未加入异常感知持久记忆。XD 未做全量评测。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 89.062% | 88.44% | UCF-Crime | 架构递进 | ⑤ 双模块微调 ＋ AAPM | 在线 ROC-AUC | +0.622 | 相对④，论文 UCF AUC 提高 1.27 个百分点，XD AP 提高 1.60 个百分点。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 无全量结果 | 88.50% / 95.25% | XD-Violence | 架构递进 | ⑤ 双模块微调 ＋ AAPM | 在线 AP / ROC-AUC | — | 相对④，论文 UCF AUC 提高 1.27 个百分点，XD AP 提高 1.60 个百分点。XD 未做全量评测。 | [表 4](https://arxiv.org/pdf/2609.07941v2#page=14) |
| 88.364% | 约 87.79% | UCF-Crime | 触发阈值 | τ = 0.55 · 严格 | 在线 ROC-AUC | — | 按图示阈值回放，保留原触发中的子集。论文数值由图中坐标读取。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 17.98% | 约 18.3% | UCF-Crime | 触发阈值 | τ = 0.55 · 严格 | Slow 触发率 | — | 本地根据 Fast 分数计算，7,167 / 39,854 次。论文触发率按图中坐标读取。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 88.773% | 约 88.01% | UCF-Crime | 触发阈值 | τ = 0.45 · 中等 | 在线 ROC-AUC | — | 按图示阈值回放，保留原触发中的子集。论文数值由图中坐标读取。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 22.52% | 约 28.4% | UCF-Crime | 触发阈值 | τ = 0.45 · 中等 | Slow 触发率 | — | 本地根据 Fast 分数计算，8,974 / 39,854 次。论文触发率按图中坐标读取。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 88.927% | 约 88.16% | UCF-Crime | 触发阈值 | τ = 0.41 · Recall@85 | 在线 ROC-AUC | — | 按图示 0.41 回放。跨数据集迁移另用 0.4073，两项单独统计。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 23.96% | 约 35.3% | UCF-Crime | 触发阈值 | τ = 0.41 · Recall@85 | Slow 触发率 | — | 本地根据 Fast 分数计算，9,550 / 39,854 次。论文触发率按图中坐标读取。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 89.014% | 约 88.44% | UCF-Crime | 触发阈值 | τ = 0.35 · Recall@90 | 在线 ROC-AUC | — | 按图示 0.35 回放。主实验实际阈值为 0.3486，触发次数不同。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 26.59% | 约 42.9% | UCF-Crime | 触发阈值 | τ = 0.35 · Recall@90 | Slow 触发率 | — | 本地根据 Fast 分数计算，10,597 / 39,854 次。论文触发率按图中坐标读取。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 缺少 Slow 分数 | 约 88.67% | UCF-Crime | 触发阈值 | τ = 0.16 · Recall@98 | 在线 ROC-AUC | — | 新增 4,169 个触发点没有 Slow 分数，仅能计算触发率。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 38.40% | 约 58.6% | UCF-Crime | 触发阈值 | τ = 0.16 · Recall@98 | Slow 触发率 | — | 本地根据 Fast 分数计算，15,303 / 39,854 次。论文触发率按图中坐标读取。 | [图 4](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 87.598% | 87.28% | UCF-Crime | 分数融合 | Replace · 只用 Slow | 在线 ROC-AUC | +0.318 | 触发时采用 Slow 分数，未触发时保留 Fast。用保存的预测复算。 | [表 5](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 88.114% | 88.08% | UCF-Crime | 分数融合 | Adaptive · 自适应 | 在线 ROC-AUC | +0.034 | 触发时令 Slow 的权重等于其自身分数，Fast 取剩余权重。用保存的预测复算。 | [表 5](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 89.028% | 88.17% | UCF-Crime | 分数融合 | Fast 30% ＋ Slow 70% | 在线 ROC-AUC | +0.858 | 固定触发位置，按已保存的 Fast 与融合分数还原 Slow 并复算。 | [表 5](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 89.062% | 88.44% | UCF-Crime | 分数融合 | Fast 40% ＋ Slow 60% | 在线 ROC-AUC | +0.622 | 主实验实测，回算一致。触发阈值 0.3486。两边均为五种策略中的最高 AUC。 | [表 5](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 88.942% | 88.26% | UCF-Crime | 分数融合 | Fast 50% ＋ Slow 50% | 在线 ROC-AUC | +0.682 | 固定触发位置，按已保存的 Fast 与融合分数还原 Slow 并复算。 | [表 5](https://arxiv.org/pdf/2609.07941v2#page=15) |
| 无全量结果 | 85.26% | UCF-Crime | 训练不足 | StreamForest 微调基线 | 在线 ROC-AUC | — | 无 Fast 的独立对照，沿用正文表 4 的基线。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 无全量结果 | 75.92% / 92.82% | XD-Violence | 训练不足 | StreamForest 微调基线 | 在线 AP / ROC-AUC | — | 无 Fast 的独立对照，沿用正文表 4 的基线。XD 未做全量评测。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 86.373% | 85.37% | UCF-Crime | 训练不足 | 仅 Fast · 正常训练 | 在线 ROC-AUC | +1.003 | 论文使用收敛权重。本地以第 6500 步为参照，按独立 Fast 分数复算。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 无全量结果 | 79.55% / 91.18% | XD-Violence | 训练不足 | 仅 Fast · 正常训练 | 在线 AP / ROC-AUC | — | 论文使用收敛权重。XD 未做全量评测。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 无全量结果 | 81.85% | UCF-Crime | 训练不足 | 仅 Fast · 训练 1/10 步数 | 在线 ROC-AUC | — | 相对正常训练，论文 UCF AUC 降低 3.52 个百分点，XD AP 降低 11.00 个百分点。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 无全量结果 | 68.55% / 85.42% | XD-Violence | 训练不足 | 仅 Fast · 训练 1/10 步数 | 在线 AP / ROC-AUC | — | 相对正常训练，论文 UCF AUC 降低 3.52 个百分点，XD AP 降低 11.00 个百分点。XD 未做全量评测。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 89.062% | 88.44% | UCF-Crime | 训练不足 | 完整模型 · Fast 正常训练 | 在线 ROC-AUC | +0.622 | 固定采用 AAPM 训练的 Slow。本地 Fast 使用第 6500 步权重。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 无全量结果 | 88.50% / 95.25% | XD-Violence | 训练不足 | 完整模型 · Fast 正常训练 | 在线 AP / ROC-AUC | — | 固定采用 AAPM 训练的 Slow。XD 未做全量评测。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 无全量结果 | 85.86% | UCF-Crime | 训练不足 | 完整模型 · Fast 训练 1/10 | 在线 ROC-AUC | — | 只替换 Fast。论文 UCF AUC 降低 2.58 个百分点，XD AP 降低 2.98 个百分点。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 无全量结果 | 85.52% / 93.84% | XD-Violence | 训练不足 | 完整模型 · Fast 训练 1/10 | 在线 AP / ROC-AUC | — | 只替换 Fast。论文 UCF AUC 降低 2.58 个百分点，XD AP 降低 2.98 个百分点。XD 未做全量评测。 | [补表 3](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=8) |
| 89.062% | 88.44% | UCF-Crime | 阈值迁移 | UCF 阈值 → UCF | 在线 ROC-AUC | +0.622 | 本地使用 UCF 训练集阈值 0.3486，主实验实测。 | [补表 4](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=9) |
| 89.000% | 88.29% | UCF-Crime | 阈值迁移 | XD 阈值 → UCF | 在线 ROC-AUC | +0.710 | 按项目 XD 阈值 0.4073 回放。保留 10,091 次触发，较 UCF 阈值低 0.062 个百分点。 | [补表 4](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=9) |
| 无全量结果 | 88.50% / 95.25% | XD-Violence | 阈值迁移 | XD 阈值 → XD | 在线 AP / ROC-AUC | — | 论文在 XD 训练集标定阈值，在 XD 测试集评测。 | [补表 4](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=9) |
| 无全量结果 | 88.52% / 95.32% | XD-Violence | 阈值迁移 | UCF 阈值 → XD | 在线 AP / ROC-AUC | — | 论文直接迁移 UCF 阈值。相对 XD 原阈值，AP 提高 0.02、AUC 提高 0.07 个百分点。 | [补表 4](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=9) |
| 无全量结果 | 94.76% | XD-Violence | 在线平滑 | 关闭在线平滑 | 原始 ROC-AUC | — | 原始融合分数，未使用 EMA 和峰值保持。 | [补图 5](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=12) |
| 无全量结果 | 88.41% | XD-Violence | 在线平滑 | 关闭在线平滑 | 原始 AP | — | 原始融合分数，未使用 EMA 和峰值保持。 | [补图 5](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=12) |
| 无全量结果 | 95.25% | XD-Violence | 在线平滑 | 默认 α = 0.60，β = 0.95 | 在线 ROC-AUC | — | 相对不平滑提高 0.49 个百分点。α 控制当前分数权重，β 控制峰值衰减。 | [补图 5](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=12) |
| 无全量结果 | 88.50% | XD-Violence | 在线平滑 | 默认 α = 0.60，β = 0.95 | 在线 AP | — | 相对不平滑提高 0.09 个百分点。正文主结果使用这组参数。 | [补图 5](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=12) |
| 无全量结果 | 95.43% | XD-Violence | 在线平滑 | 最高 AUC · α = 0.80，β ≈ 0.88 | 在线 ROC-AUC | — | 40 组中的最高值，比默认高 0.18 个百分点。图例把网格点 0.875 写作 0.88。 | [补图 5](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=12) |
| 无全量结果 | 89.16% | XD-Violence | 在线平滑 | 最高 AP · α = 0.80，β = 0.80 | 在线 AP | — | 40 组中的最高值，比默认高 0.66 个百分点。与最高 AUC 的参数不同。 | [补图 5](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=12) |
| 无全量结果 | 0.79 / 2.15 | XD-Violence | 在线平滑 | 5 × 8 网格 · 40 组 | AUC / AP 极差（百分点） | — | α 从 0.4 至 0.8，步长 0.1。β 从 0.800 至 0.975，步长 0.025。仅列论文明确给出的数值。 | [补图 5](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=12) |
| 未作同例分析 | 抑制 12 次误报 | XD-Violence | 定性案例 | Fast 与 Slow 互补 | 事件发生前 | — | 单个片段。事件中 Slow 分数短时下滑时，Fast 仍使融合分数超过确认阈值。 | [补图 4](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=11) |
| 未作同例分析 | 抑制正常时段波动 | UCF-Crime | 定性案例 | Fighting003 | 在线平滑行为 | — | 单视频示例。对照原始分数与三组平滑参数 (α, β)，分别为 (0.4, 0.80)、(0.6, 0.95)、(0.8, 0.95)。 | [补图 6](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=13) |
| 未作同例分析 | 填补事件内短暂低谷 | XD-Violence | 定性案例 | Braveheart | 在线平滑行为 | — | 单视频示例。对照原始分数与三组平滑参数 (α, β)，分别为 (0.4, 0.80)、(0.6, 0.95)、(0.8, 0.95)。 | [补图 6](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=13) |
| 未作同例分析 | 可能合并相邻事件 | XD-Violence | 定性案例 | v=icBUb7EOQ4o | 在线平滑行为 | — | 单视频示例。对照原始分数与三组平滑参数 (α, β)，分别为 (0.4, 0.80)、(0.6, 0.95)、(0.8, 0.95)。 | [补图 6](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=13) |
| 87.348% | 未报告 | UCF-Crime | 单帧扩展 | 仅 Fast 微调 | 在线 ROC-AUC | — | 每组取末帧。由独立预测复算。论文表 4 的单帧为零样本，配置不同。 | — |
| 88.790% | 未报告 | UCF-Crime | 单帧扩展 | 单帧 Fast ＋ Slow | 在线 ROC-AUC | — | 12 月 6 日评测。相对四帧主实验低 0.272 个百分点。Slow 触发后仍读四帧。 | — |
| 88.882% | 未报告 | UCF-Crime | 本地记忆消融 | 单帧 · Full 对照 | 在线 ROC-AUC | — | 五组均使用单帧 Fast，独立重训 Slow，种子 42。 AP 45.837%。 | — |
| 88.423% | 未报告 | UCF-Crime | 本地记忆消融 | 去长期记忆读取 PEMF | 在线 ROC-AUC | — | AUC 较 Full 下降 0.459 个百分点，视觉 token 减少 23.13%。 AP 46.376%。 | — |
| 88.497% | 未报告 | UCF-Crime | 本地记忆消融 | 去短期记忆读取 SFTW | 在线 ROC-AUC | — | AUC 较 Full 下降 0.385 个百分点，视觉 token 减少 24.74%。 AP 43.817%。 | — |
| 88.859% | 未报告 | UCF-Crime | 本地记忆消融 | 去异常池 Pool | 在线 ROC-AUC | — | AUC 较 Full 下降 0.022 个百分点，视觉 token 减少 9.99%。 AP 44.092%。 | — |
| 87.921% | 未报告 | UCF-Crime | 本地记忆消融 | 去当前感知 Current | 在线 ROC-AUC | — | AUC 较 Full 下降 0.961 个百分点，视觉 token 减少 42.14%。 AP 43.499%。 | — |
| 39,854 | 34,670 | UCF-Crime | 推理效率 | 四帧网格 | 查询总数 | — | 论文取始终调用 Slow 的基线次数。本地每 4 个采样帧查询一次，查询总数不同。 | [表 3](https://arxiv.org/pdf/2609.07941v2#page=12) |
| 11,134 | 15,955 | UCF-Crime | 推理效率 | 四帧网格 | Slow 调用次数 | — | 本地触发率 27.94%。调用总量受查询数和触发率影响。 | [表 3](https://arxiv.org/pdf/2609.07941v2#page=12) |
| 72.06% | 54.0% | UCF-Crime | 推理效率 | 四帧网格 | Slow 调用减少比例 | — | 本地按 1 − 11,134 / 39,854 计算。论文基线为 34,670 次，查询总量不同。 | [表 3](https://arxiv.org/pdf/2609.07941v2#page=12) |
| 130.9 | 22.1 | UCF-Crime | 推理效率 | 四帧网格 | 常规路径（ms/次） | — | Fast 加记忆更新。本地四卡分视频并行，论文使用单卡 H100。 | [表 3](https://arxiv.org/pdf/2609.07941v2#page=12) |
| 1011.7 | 269.5 | UCF-Crime | 推理效率 | 四帧网格 | 触发路径（ms/次） | — | 估算。常规路径加触发额外耗时 880.8 ms，其中 Slow 评分 783.9 ms。 | [表 3](https://arxiv.org/pdf/2609.07941v2#page=12) |
| 377.0 | 98.3 | UCF-Crime | 推理效率 | 四帧网格 | 平均延迟（ms/次） | — | 本地按 130.9 + 880.8 × 11,134 / 39,854 估算。论文值照录，用表 3 调用占比加权无法还原，硬件也不同。 | [表 3](https://arxiv.org/pdf/2609.07941v2#page=12) |
| 39,854 | 未报告 | UCF-Crime | 推理效率 | 单帧 | 查询总数 | — | 每 4 个采样帧查询一次，Fast 仅看末帧。 | — |
| 13,824 | 未报告 | UCF-Crime | 推理效率 | 单帧 | Slow 调用次数 | — | 本地触发率 34.69%。调用总量受查询数和触发率影响。 | — |
| 65.31% | 未报告 | UCF-Crime | 推理效率 | 单帧 | Slow 调用减少比例 | — | 以每次查询都调用 Slow 为基线，按各自的查询总数计算。 | — |
| 69.6 | 未报告 | UCF-Crime | 推理效率 | 单帧 | 常规路径（ms/次） | — | Fast 加记忆更新。本地四卡分视频并行。 | — |
| 924.1 | 未报告 | UCF-Crime | 推理效率 | 单帧 | 触发路径（ms/次） | — | 估算。常规路径加触发额外耗时 854.5 ms，其中 Slow 评分 774.2 ms。 | — |
| 366.0 | 未报告 | UCF-Crime | 推理效率 | 单帧 | 平均延迟（ms/次） | — | 估算。常规路径加触发率乘额外耗时。仅供参考。 | — |
| 16 / 163 | 45 / 163 | UCF-Crime | 单视频 | 四帧网格 · Shooting022 | 触发次数 / 查询数 | — | 本地触发率 9.82%，论文为 27.6%。本地没有逐查询延迟分位数。 | [补表 5](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=10) |
| 46.200% / 46.191% | 未报告 | UCF-Crime | 补充精度 | 四帧网格 · 完整模型 | 在线 AP / PR-AUC | — | 原始 AUC 87.705%，高斯 AUC 88.161%。高斯平滑使用未来帧，仅作参考。 | — |
| 31.016% / 30.995% | 未报告 | UCF-Crime | 补充精度 | 四帧网格 · 仅 Fast | 在线 AP / PR-AUC | — | 原始 AUC 85.589%，高斯 AUC 86.069%。高斯平滑使用未来帧，仅作参考。 | — |
| 46.568% / 46.557% | 未报告 | UCF-Crime | 补充精度 | 单帧 · 完整模型 | 在线 AP / PR-AUC | — | 原始 AUC 87.185%，高斯 AUC 87.582%。高斯平滑使用未来帧，仅作参考。 | — |
| 35.449% / 35.426% | 未报告 | UCF-Crime | 补充精度 | 单帧 · 仅 Fast | 在线 AP / PR-AUC | — | 原始 AUC 85.489%，高斯 AUC 85.994%。高斯平滑使用未来帧，仅作参考。 | — |
| 45.837% / 45.823% | 未报告 | UCF-Crime | 补充精度 | 单帧 · Full 对照 | 在线 AP / PR-AUC | — | 原始 AUC 87.185%，高斯 AUC 87.599%。高斯平滑使用未来帧，仅作参考。 | — |
| 46.376% / 46.367% | 未报告 | UCF-Crime | 补充精度 | 去长期记忆读取 PEMF | 在线 AP / PR-AUC | — | 原始 AUC 86.805%，高斯 AUC 87.209%。高斯平滑使用未来帧，仅作参考。 | — |
| 43.817% / 43.786% | 未报告 | UCF-Crime | 补充精度 | 去短期记忆读取 SFTW | 在线 AP / PR-AUC | — | 原始 AUC 86.844%，高斯 AUC 87.261%。高斯平滑使用未来帧，仅作参考。 | — |
| 44.092% / 44.077% | 未报告 | UCF-Crime | 补充精度 | 去异常池 Pool | 在线 AP / PR-AUC | — | 原始 AUC 87.086%，高斯 AUC 87.502%。高斯平滑使用未来帧，仅作参考。 | — |
| 43.499% / 43.482% | 未报告 | UCF-Crime | 补充精度 | 去当前感知 Current | 在线 AP / PR-AUC | — | 原始 AUC 86.479%，高斯 AUC 86.848%。高斯平滑使用未来帧，仅作参考。 | — |
| 85.580% / 29.265% | 未报告 | UCF-Crime | 补充精度 | 四帧网格 · 完整模型 | 内置 Fast 原始 AUC / AP | — | 完整管线内的 Fast 原始分数，未经平滑。与独立 Fast 运行的批量不同。 | — |
| 85.504% / 32.445% | 未报告 | UCF-Crime | 补充精度 | 单帧 · 完整模型 | 内置 Fast 原始 AUC / AP | — | 完整管线内的 Fast 原始分数，未经平滑。与独立 Fast 运行的批量不同。 | — |
| 85.496% / 32.481% | 未报告 | UCF-Crime | 补充精度 | 单帧 · Full 对照 | 内置 Fast 原始 AUC / AP | — | 取完整管线内的 Fast 原始分数，未经平滑。五组记忆消融共用同一组 Fast 分数。 | — |
| 114.88 / 16.42 | 未报告 | UCF-Crime | 吞吐量 | 四帧网格 · 完整模型 | 原帧 / 采样 FPS | — | 四卡处理 02:41:18，每秒 4.12 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 214.51 / 30.67 | 未报告 | UCF-Crime | 吞吐量 | 四帧网格 · 仅 Fast | 原帧 / 采样 FPS | — | 四卡处理 01:26:23，每秒 7.69 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 114.56 / 16.38 | 未报告 | UCF-Crime | 吞吐量 | 单帧 · 完整模型 | 原帧 / 采样 FPS | — | 四卡处理 02:41:45，每秒 4.11 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 224.53 / 32.10 | 未报告 | UCF-Crime | 吞吐量 | 单帧 · 仅 Fast | 原帧 / 采样 FPS | — | 四卡处理 01:22:32，每秒 8.05 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 100.95 / 14.43 | 未报告 | UCF-Crime | 吞吐量 | 单帧 · Full 对照 | 原帧 / 采样 FPS | — | 四卡处理 03:03:34，每秒 3.62 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 110.69 / 15.83 | 未报告 | UCF-Crime | 吞吐量 | 去长期记忆读取 PEMF | 原帧 / 采样 FPS | — | 四卡处理 02:47:25，每秒 3.97 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 110.58 / 15.81 | 未报告 | UCF-Crime | 吞吐量 | 去短期记忆读取 SFTW | 原帧 / 采样 FPS | — | 四卡处理 02:47:34，每秒 3.96 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 95.49 / 13.65 | 未报告 | UCF-Crime | 吞吐量 | 去异常池 Pool | 原帧 / 采样 FPS | — | 四卡处理 03:14:03，每秒 3.42 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 110.89 / 15.85 | 未报告 | UCF-Crime | 吞吐量 | 去当前感知 Current | 原帧 / 采样 FPS | — | 四卡处理 02:47:06，每秒 3.97 次查询。原帧 FPS 按时间线覆盖计，采样 FPS 按实际抽帧计。 | — |
| 6,903.93 | 未报告 | UCF-Crime | 记忆开销 | 单帧 · Full 对照 | 视觉 token / 触发 | — | Slow 评分 788.9 ms/次，峰值显存 21.89 GiB。Slow 有效训练用时约 20:11:29。 | — |
| 5,307.28 | 未报告 | UCF-Crime | 记忆开销 | 去长期记忆读取 PEMF | 视觉 token / 触发 | — | Slow 评分 610.7 ms/次，峰值显存 21.60 GiB。Slow 有效训练用时约 24:46:14。 | — |
| 5,195.76 | 未报告 | UCF-Crime | 记忆开销 | 去短期记忆读取 SFTW | 视觉 token / 触发 | — | Slow 评分 600.3 ms/次，峰值显存 21.62 GiB。Slow 有效训练用时约 14:45:21。 | — |
| 6,214.22 | 未报告 | UCF-Crime | 记忆开销 | 去异常池 Pool | 视觉 token / 触发 | — | Slow 评分 766.7 ms/次，峰值显存 21.74 GiB。Slow 有效训练用时约 22:10:05。 | — |
| 3,994.52 | 未报告 | UCF-Crime | 记忆开销 | 去当前感知 Current | 视觉 token / 触发 | — | Slow 评分 512.3 ms/次，峰值显存 21.47 GiB。Slow 有效训练用时约 22:23:19。含 78 次空读取。 | — |
| 248,549 | 约 240,000 | UCF + XD | 训练配置 | 四帧网格 | 平衡后网格样本 | — | UCF-Crime 提供 86,257 张，XD-Violence 提供 162,292 张，含训练和验证划分。 | [补表 1](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=6) |
| 32 / 8 | 32 / 2 | UCF + XD | 训练配置 | 四帧网格 | 有效批量 Fast / Slow | — | Fast 全局批量一致。Slow 按本地 97,152 条实际训练样本和 12,144 步推算。 | [补表 1](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=6) |
| 81.602% / 73.782% | 未报告 | UCF + XD | 训练验证 | 四帧网格 · 第 6500 步 | 验证 AUC / 准确率 | — | 第 3750 步验证 AUC 最高为 82.192%，结束时重载失败。正式检测采用第 6500 步。 | — |
| 80.384% / 71.396% | 未报告 | UCF + XD | 训练验证 | 单帧 · 第 3750 步 | 验证 AUC / 准确率 | — | 单帧 Fast 最终验证结果。验证集与 UCF-Crime 帧级测试集分开统计。 | — |
| 10:16:44 | 未报告 | UCF + XD | 阶段耗时 | 四帧网格 | 数据准备（时分秒） | — | 按日志估算。按抽取的源帧计，含重叠和复用。采样吞吐 27.38 FPS。 | — |
| 07:37:51 | 约 12–14 小时 | UCF + XD | 阶段耗时 | 四帧网格 | Fast 训练（时分秒） | — | 耗时含验证，帧数只计训练输入。采样吞吐 34.34 FPS。论文使用单张 H100，本地四卡。 | [补表 1](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=6) |
| 21:39:21 | 未报告 | UCF + XD | 阶段耗时 | 四帧网格 | Fast 分数预计算（时分秒） | — | 按日志估算。按源采样帧计，去除补齐批次的重复输入。采样吞吐 105.16 FPS。 | — |
| 20:05:20 | 约 14–16 小时 | UCF + XD | 阶段耗时 | 四帧网格 | Slow 训练（时分秒） | — | 采样帧数由训练记录重建。采样吞吐 28.78 FPS。论文使用单张 H100，本地四卡。 | [补表 1](https://huiyuiui.github.io/ReactVAU/static/pdfs/ReactVAU_supp.pdf#page=6) |
| 02:41:46 | 未报告 | UCF-Crime | 阶段耗时 | 四帧网格 | 完整 VAD 评测（时分秒） | — | 含初始化和结果保存，时间长于纯处理阶段。采样吞吐 16.38 FPS。 | — |
| 62:21:01–63:00:40 | 未报告 | UCF + XD | 阶段耗时 | 四帧网格 | 五阶段累计（时分秒） | — | 不含独立 Fast 评测、重试和等待。网格版区间来自预计算耗时估算。 | — |
| 24.11–24.50 亿 | 未报告 | UCF + XD | 阶段开销 | 四帧网格 | 五阶段有效 token | — | 估算范围。含视觉和文本、训练答案及验证，排除填充与反向传播。 | — |
| 10:04:13 | 未报告 | UCF + XD | 阶段耗时 | 单帧 | 数据准备（时分秒） | — | 按抽取的源帧计，含重叠和复用。采样吞吐 27.95 FPS。 | — |
| 07:12:56 | 未报告 | UCF + XD | 阶段耗时 | 单帧 | Fast 训练（时分秒） | — | 耗时含验证，帧数只计训练输入。采样吞吐 9.08 FPS。 | — |
| 16:50:13 | 未报告 | UCF + XD | 阶段耗时 | 单帧 | Fast 分数预计算（时分秒） | — | 按源采样帧计，去除补齐批次的重复输入。采样吞吐 135.26 FPS。 | — |
| 19:33:44 | 未报告 | UCF + XD | 阶段耗时 | 单帧 | Slow 训练（时分秒） | — | 采样帧数由训练记录重建。采样吞吐 29.55 FPS。 | — |
| 02:42:06 | 未报告 | UCF-Crime | 阶段耗时 | 单帧 | 完整 VAD 评测（时分秒） | — | 含初始化和结果保存，时间长于纯处理阶段。采样吞吐 16.34 FPS。 | — |
| 56:23:12 | 未报告 | UCF + XD | 阶段耗时 | 单帧 | 五阶段累计（时分秒） | — | 不含独立 Fast 评测、重试和等待。网格版区间来自预计算耗时估算。 | — |
| 24.27–24.69 亿 | 未报告 | UCF + XD | 阶段开销 | 单帧 | 五阶段有效 token | — | 估算范围。含视觉和文本、训练答案及验证，排除填充与反向传播。 | — |
