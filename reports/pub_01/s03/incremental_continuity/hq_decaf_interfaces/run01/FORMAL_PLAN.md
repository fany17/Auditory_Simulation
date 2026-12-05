# D34 完整九fit：实际源码、冻结预算与执行状态

最新状态：九fit已全部真实退出0，共174695更新/3037完整epoch/337次部署验证，原监督器已退出；独立缓存数值与完整中文图文均PASS_WITH_LIMITATIONS，增益未成立。[完整结果](REPORT.md)。下文保留原启动计划和首个真实更新快照，不代表当前仍在运行。D35科学矩阵见[实际决定](COORDINATOR_NEXT_DECISION.md)，其正式fit尚未启动。

2026-12-02。正式矩阵已由[协调决定](COORDINATOR_EXECUTION_DECISION.md)确定。12次真实TRAIN工程更新完成并实际退出0；新loss修正与坐标/缓存/非finite差异检查均为合成，0额外真实optimizer更新、0 VAL性能pilot。协调已实际审读最终V02，核38源/资产、521路径stamp、四份工程实际0退出及全部预算，2203 `EXECUTION_REVIEW.json` 已绑定a765b234…并放行。**唯一正式队列已真实启动：supervisor3433090/UID1012/startticks147227595；首两项HQ worker3433094/ticks147227600与3433097/ticks147227612分别绑定CPU0–3/GPU-be77、CPU4–7/GPU-cd05，自身PREIMPORT/STARTED一致，首快照均epoch50/300更新。**继续原九fit，不重复启动、恢复或按中途分数改动。

## 当前唯一正式版本

- 2203新根：`/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202`。
- `input_v05/pub_01_s03_ss07_hq_decaf_{run,model,data,eval}.py`四个实际运行源。自写HQ按固定规格实现；完整DECAF直接复用固定MIT模型模块，绝不执行作者train/test main。
- [PROTOCOL_V02.json](PROTOCOL_V02.json) SHA **a765b234314ed542cfada690c5b162f3ce50ea9252d646e451bb73b64b6bafc6**，由[FROZEN_V02.json](FROZEN_V02.json)绑定。实际run源SHA `f335e8f12e3478a828a85e0a7413db7d6ca80349d168484c5b76fedd7e908785`；model `d58adefc4d13f839b3cbd5cae6825c63aea270f25189be240b508e40dcc7f55c`；data `15c08dfc5ff3ff0ff70dc4ce45292a5c503555d496fa0764b9bff1428e33e7f4`；eval `9e24870e45c06f8d332c5afe23b49dc429f9d51c81038a2dddc8621283fcaf1b`。
- 同时绑定D29 INPUTS、原VAL block JSON、426TRAIN拟合NORM、实际决定副本、原工程/修正/坐标回执及作者文本身份。只对原EEG/包络核size/mtime stamp，不重新hash大数组。每worker科学import前验证源/协议/资产与自身GPU/四核绑定。
- 原 `input_v01`工程、`input_v02`loss修正、`input_v03`坐标检查、`input_v04/PROTOCOL_V01`均保留；V01正式草案从未launch。当前V02只是一次集中实现补充，科学矩阵不变。

## 完整训练与选点

三个角色×1024/2026/31415，共九个fresh fits，HQ→匹配EEG→完整DECAF的队列，每卡最多一个worker。HQ320点、one-hot71在模型内部从原ID−1生成（入口是int64[B]，不是预先浮点one-hot）；8层/128维/2头、外dropout.3/attn.1/线性输出。TRAIN float64全局通道/目标统计后转float32；1000轮，每轮426条抽一个crop、shuffle/drop_last，6步/轮，满6000更新。每10轮原752块49人宏r选最佳，100候选；严格`>`，不早停，末轮1000的未校准物理诊断/r亦保留。

DECAF匹配控制与完整模型同seed构造出相同初始EEG状态；同专用shuffle生成器、相同当前输入/优化器/loss/grid。完整模块训练会消耗额外随机数，不声称dropout逐位置相同。当前224/过去224、整体448/hop89、B64/drop_last、4235步/轮；完整教师仅TRAIN过去真包络独立minmax取末192，ratio1。部署用前一224原sigmoid EEG输出末192，当前预测独立minmax；首224当前分支fallback。每轮同752块部署r验证，10轮上限/pat3，无teacher VAL。全部lag0，不还原论文500ms或上一融合反馈。

训练各角色保留源有效Adam/调度调用顺序；HQ StepLR50/.9，DECAF第一步Adam3e−4后Noam，warmup12705步。HQ/DECAF原Pearson epsilon规则各自保留；DECAF常量预测不再切断原平滑梯度。HQ平方根0用有限极限防护而非声称作者NaN autograd等价。所有标准化先保持源float64运算，再转模型float32。每epoch/每验证轨迹留存，CURRENT/SELECTED与RNG/Adam/调度/order/cursor/协议绑定；全部**fresh-start-only**，`--resume`在科学import前拒绝，失败不自动重试或丢弃旧尝试。

## 评分、尺度、干预与完整成本

原752块/2,887,631点/49人主mask不变；所有角色另用相同去首224共同支持（共移除10927点）评分，HQ也同样移除以保持可比。原生HQ9142个5秒窗、DECAF6518个有过去窗与60秒指标，从相同选中预测取出，无第二轮EEG推理。

每个SELECTED模型在TRAIN原Hann正支持与完整320/224瓦片交集上闭式拟合一个正全局a/b，共9次/18参数；实际支持HQ24,232,314点/模型，DECAF24,241,286点/模型。模型、norm、a/b、预测cache全部仅服务器。主MSE使用合法校准物理输出；DECAF校准前只称未校准数值诊断，HQ先逆TRAIN目标标准化。正仿射后的原始部署r与选中r要求差≤1e−8。HQ非选中末轮不额外拟合尺度。

完整模型另给prior0冻结当前分支及同过去192反转，保持当前encoder/raw缓存与同一a/b，首段fallback相同；只用原始部署选epoch。它们不替代另训匹配控制。0额外专家EEG前向/fit；只反转额外forecaster/gate。所有3seed/逐块/49人/5story均保存，退化不删窗。

| 成本口径 | 完整上限；实际逐job记录 |
| --- | ---: |
| 正式神经optimizer更新/EEG训练forward calls | 272,100 |
| 训练EEG窗口 | 17,414,400 |
| 当前监督目标/EEG sample-times | 4,011,417,600 |
| 完整模型额外过去真目标minmax读取点呈现 | 1,821,388,800 |
| 完整模型送入forecaster的192点真历史呈现 | 1,561,190,400 |
| TRAIN forecaster/动态门调用、窗口 | 127,050 / 8,131,200 |
| 选点+TRAIN尺度EEG预测窗口、record内B64调用 | 4,403,757 / 78,891 |
| 上述forecaster/gate窗口（含反转）、调用 | 753,312 / 13,653 |
| 必要既有工程真实TRAIN更新 | 12（单列，不计正式272100） |

当前监督点与额外真历史是不同用途，不把输入权限加成独立训练样本。实际早停会降低预算；每job对EEG窗/calls、forecaster/gate窗/calls作精确断言，最终sum对全预算断言。动态门未启用的prior0只复用当前缓存。所有batch尾均为实际变长batch，不padding额外EEG窗口。

## 资源和执行边界

双L40每卡一worker、每worker四核/RAM32GiB/GPU32GiB，float32、TF32off、无AMP、cuDNNbenchmarkoff；根8GiB、SATA保留64GiB。单fit8h、队列48h是根据实测训练/合成验证吞吐并给宽松余量的工程上限，不承诺完成wall，也不以到点删结果或自动换预算。源mmap只读、统计/预测复用，预估状态+缓存在上界内，不删除旧资料。

supervisor自己持有Popen，所有退出按真实wait收束；`poll()==None`后读/proc发生正常退出竞态时重poll，下一轮正常wait，不能因此终止另一fit。非finite raw预测/corr输入或统计/校准充分统计/系数明确失败，只有真实零方差r=0；不把NaN评分隐式变0。全部失败留痕并停止本矩阵，不自行恢复重训。GPU admission核无既有compute client。

## 必要验证与局限

12更新工程见[ENGINEERING.md](ENGINEERING.md)，不是性能评估；[loss_correction_v02](loss_correction_v02/COMPLETED.json)四case与作者loss输出差0、最大梯度差5.82e−11，真实退出0；[geometry_check_v01](geometry_check_v01/COMPLETED.json)原JSON几何下752/49/5、共同warmup、native窗口、仿射手算误差<6e−15及跨B64缓存索引差0，0实际数组/NN/optimizer；[finite_check_v01](finite_check_v01/COMPLETED.json)对NaN/Inf/缓存/校准的5个反例正确拒绝，真常量r0，实际退出0。没有再做12更新、VAL pilot或论文旧test核验。

这仍是不同论文方法在已反复开发的同TRAIN/VAL上的适配比较；不是原论文原数据/原选择规则复现，不证明样本级因果、独立SOTA或新算法贡献。C/K继续冻结，完整DECAF阴性也不追加网格。当前仅进入已授权唯一矩阵，goal继续ACTIVE。
