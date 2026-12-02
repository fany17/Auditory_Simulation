# D35：官方 HQ 个人适配控制

2026-12-03完成补充：原147项全部成功退出，原监督已退出，5,864,581更新/809轮/80项选−1。个人HQ均r0.188496636，仍低C；完整保存状态/缓存独立审计实际PASS_WITH_LIMITATIONS，范围见[协调审阅](COORDINATOR_RESULT_REVIEW.md)。完整[REPORT](REPORT.md)、[REVIEW](REVIEW.md)和[单一下一方向提案](NEXT_SCOPE.md)已落盘；原source/protocol保持冻结，后续未新fit。下文启动快照与预定上限保留为历史，不当作仍在训练。

所属：`PUB-01-S03_SS07`。D34 已完整完成、独立复核并归档。D35 科学矩阵已由 [协调决定](../../hq_decaf_interfaces/run01/COORDINATOR_NEXT_DECISION.md) 审定，工程与正式执行审阅已通过。唯一原队列已于 2026-12-02 12:23 UTC 实际启动，监督器3455361/UID1012/startticks148647314；按冻结资源门从2→4→8项准入，未重启或改源。首批两项必需−1复核的物理输出与 r/MSE 最大差均0，随后已有真实正式更新；这不是完整性能结果。[启动原凭据](LAUNCH_OBSERVATION_V01.json) 保存各 worker 自身与父观察身份、绑定及实际更新，未读取中途性能选择新矩阵。

## 科学问题与不变条件

本轮检验 D34 的共享 HQ 在与 D27/D29 同一 49 人个人适配口径下的性能。普通个人微调只是强基线补齐，不称方法创新或 SOTA。此前共享 HQ 的均 r=0.181099323852387；冻结双专家 C 为 0.231533661037911。二者训练方式不同，不能将其差值全部归因架构。

三种子 1024/2026/31415 × 全 49 人，共 147 项。每项由 D34 对应 SELECTED 初始化（1000/960/960 轮），保留完整 11,094,273 参数 HQ、71 维原 ID 条件器、原 dropout；只使用该人的原 305 TRAIN 子集和对应一条 VAL。全局 TRAIN norm 与各 seed 原 TRAIN 正仿射 a/b 冻结，不进行个人或 VAL 尺度拟合。规范化先保持源 float64 运算，再转网络 float32；物理输出桥与监督保持 float64。所有权重、数据、a/b、norm 和预测 cache 仅留 2203。

每人按原记录顺序构造 512 点、hop6、B8 监督，包含尾批，不打乱。按有效目标 mask 去重同一 B8 内的全局 320 输入瓦片；完整 320 前缀不变。有效尾部仅接真实 `[N−320,N)` 输入所对应的后缀，不补零、不改 N、不覆盖此前完整瓦片。各 752 块 VAL 输出坐标及 B64 原生推理与 D34 相同，不增加 Hann 拼接。

采用 D29 原目标：0.8 × 批次有效点总体 MSE − 0.2 × 逐窗 r 平均，Pearson 分母 sqrt(SSp×SSy) 下限 1e−5。AdamW 基准 lr=1e−5、基准 WD=.01；原 CyclicLRWithRestarts（10、1.2、cosine、min_lr=1e−7）同时调整学习率与权重衰减，其中实际 WD 为基准 WD × eta × sqrt(B/(epoch_size×restart_period))，不是全程固定 .01。每 epoch 开始 scheduler.step，每次 optimizer.step 后 batch_step。最多 21 轮、patience5，严格 VAL r 改善，含 −1 起点回退，不选择种子或人员。

147 项各自必需的 −1 VAL 评价同时与 D34 原 SELECTED_CACHE 和 original_BLOCKS.csv 比较：物理波形最大绝对差门 2e−5，块 r/MSE 门 1e−5，正式开始前冻结。每次选中只保存该次评价的 cache，最终直接对保存 cache 评分，不额外跑 NN。无额外完整共享 VAL pilot。

## 精确上限与执行保护

| 项目 | 全 49 人单 pass | 三 seed × 21 pass 上限 |
|---|---:|---:|
| 512 监督窗 | 2,846,186 | 179,309,718 |
| optimizer 更新 | 355,800 | 22,415,400 |
| 有效目标呈现 | 1,457,169,056 | 91,801,650,528 |
| 有效 320 输入窗 | 968,520 | 61,016,760 |
| 真实尾输入窗 | 1,195 | 75,285 |

VAL 上限含 −1 与 21 轮：3,234 个人评价、603,372 个 320 窗、10,758 次 record-local B64 调用、193,079,040 输入点。实际早停后的数量逐项记账。上限不是预定必须消耗的训练量。

工程实测 CURRENT=133,392,585 B、模型文件=44,426,995 B。147 双文件加 8 个 CURRENT 原子临时文件为 27,206,618,940 B；含工程原件、状态增量、预测和轨迹余量的冻结 forecast=27,693,690,208 B，小于 32 GiB 根目录 cap。SATA 始终保留 64 GiB，不删除旧资料或复制继承权重。

最多 8 worker，每 GPU 4 个、每 worker 4 CPU；GPU cap3 GiB、RSS cap4 GiB，整卡保留4 GiB、主机 RAM 保留64 GiB。初始2项，只有原身份、实际完整个人 TRAIN cache 已加载、真实正式更新至少100步及资源余量均成立，才升至4/8并发；不以任何中途成绩扩并发或改矩阵。工程短时吞吐不能直接按8倍线性加速。单 fit24小时、queue336小时仅为保护上限，不是预计耗时。

fresh-start-only，禁止 resume、自动重试和第二次 launch。CURRENT 保存网络、Adam、RNG、scheduler、实际 epoch/next_step 与累计读取/计数作为证据；不声称下一步恢复等价。SELECTED 仅保存模型及身份，无重复 norm/初始权重。父进程持有实际 Popen 并 wait，每项保存自身 PREIMPORT/STARTED 与父观察 PID/UID/startticks/CPU/GPU，正常退出的 /proc 竞态不误报为资源失败。

## 来源、版本与交付

服务器唯一根：`/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_hq_control_20261202`。工程原 `input_v01/ENGINEERING_PROTOCOL_V01.json` 保留；正式 `input_v02/PROTOCOL_V01.json` SHA `55440da976644bd267d653e3b5a0e2efa66bbd66aaae66707705a79b735890e3`，FROZEN 绑定 26 源/小资产与 530 已有 stamp。含 D29 INPUTS、原 mask、实际读取的三 seed original_BLOCKS.csv、D34 规范化/正仿射身份、模型/调度源与已审权重/cache 身份。复用已核验权重 SHA 和现有 size/mtime，不重哈希原 EEG 大文件。

工程结果见 [ENGINEERING.md](ENGINEERING.md)；完整正式结果尚未产生。完成后报告全部 147 项、−1 回退、逐 epoch、逐人、逐块、story、实际计算与继承 HQ 成本，不只呈现均值或最佳人。独立复核由协调负责，本执行稿不预写独立 PASS。原共享 HQ 的 18,000 更新及约1.30235 worker-h 是继承成本；DECAF 的训练不是本轮初始化成本。既有个人 C/K 的不同继承链及反复开发 VAL 暴露继续列出，不能当同预算盲法验证。

数据/权重/信号计算仅 2203；旧 test、外部数据与患者数据均不读取。Windows 只保留代码、协议、轻量标量证据和图文。矩阵结束后的方法变化另由完整结果决定，不自动新增训练。

最终标量后处理源为 `scripts/pub_01_s03_ss07_personal_hq_report.py`，服务器 `REPORT_SOURCE_V01.py`，SHA `31951e0d0bd52aeed49735987dc3428a8b799f720802a9942ec864d9bc340513`。要求原监督器实际退出、COMPLETED、147项真实Popen.wait EXIT0后才读取完整CSV/JSON；不打开模型/预测数组、norm或a/b，不重复协调缓存审计。预定6角色18规则、882人行、2256新块、全部训练轨迹/成本及7图；人员bootstrap先在各人内平均3seed，仅作探索性依赖敏感性，不作确认性证据。当前实际仅验证未完成拒绝门，见 [REPORT_GATE_CHECK](REPORT_GATE_CHECK_V01.json)，报告结果目录尚未创建，0新增NN/优化。
