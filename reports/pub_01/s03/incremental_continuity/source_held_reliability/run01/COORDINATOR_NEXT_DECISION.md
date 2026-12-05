# D33 后续决定：补齐可执行的强方法对照

2026-12-02。D33 完整矩阵及独立保存/缓存复算已经完成，七图和全文已实际审阅。当前停止扩展这组 K/I/H 特征、alpha 范围、历史长度、epoch 或校准分折。保留原固定 C 和来源留出 K 的全部结果与成本；K 的 +0.000062121 开发收益及去 book5_2 后翻负必须一并保留。整体科研 goal 继续 ACTIVE。

## 下一工作的问题和依据

同任务强方法比较仍缺实际运行的完整 DECAF，以及官方 HappyQuokka 条件化模型。现有 Transformer-CLIP、Sea-Wave 和自定义预测历史后处理没有填补这两个方法链的空缺。HappyQuokka 原文明确采用前归一化 Transformer，并为已见人员加入全局条件器；其官方仓库也明确该条件器的使用范围。[作者原文](https://arxiv.org/abs/2305.06806) · [官方实现入口](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge)。目前只确认该来源与范围，完整源码等价性由下面的实现核对落实。

DECAF 的 EEG 解码、包络预测和动态融合提供一个可执行的完整连续性参照。论文和固定公开实现间的 teacher 验证、预测历史推理、窗口长度及 EEG 延时差异，已在既有[固定源码审计](../../metadata_review/code_review/decaf_protocol_20261106/REPORT.md)中定位；必须进入实际设计，不能沿用代码名就声称论文同条件。[DECAF 原文](https://arxiv.org/html/2602.19395v1)。

这一步直接服务于用户的性能/SOTA目标：建立足量训练的、可比较的强方法链，并验证完整预测先验在部署输入下是否优于其 EEG-only 控制。暂不承诺它胜出，也不把复现既有方法当作新算法贡献。

## 执行端现在完成的具体工作

在当前 SS07 内准备源码接口和预算，不新建旁支任务。沿用已审 carankt/DECAF 固定版本，读取官方 HappyQuokka 的原模型、loader、条件器、训练/选点入口及许可；固定必要源版本。若官方仓库缺少再发布许可，不把源直接纳入本仓库，明确自写实现与原文/代码的关系。无需新权重、数据下载或任何测试集读取。

最小科学角色是：官方 HappyQuokka 强参照、DECAF 的实际 EEG-only 匹配控制、完整 DECAF。**只有源码与调用路径证明前两者等价，才能复用成两个实际训练臂；否则保留三个角色并披露差别，最多三角色×原三 seed，共九 fit 的预算候选。**不能把不同 EEG backbone 的差异直接归因于历史模块。当前尚未冻结正式 fit 数或训练轮数，不自动启动。

实际核对需给出两个可执行方案及其差异：保留作者原生处理/评分的参考方式，以及在原 426 TRAIN / 49 VAL、原 752 块上进行统一开发比较的适配方式。每种都须明确完整活跃参数、subject 条件器、官方 HappyQuokka 的 5 秒与 DECAF 的 3/3.5 秒几何、500 ms 延时的实际原始 EEG 支持、过去/当前窗口与记录边界、归一化、目标 min–max 及 60 秒物理输出的尺度处理。每个目标变换只在合法 TRAIN 拟合；禁止用 VAL 真包络恢复预测尺度。

协调已进一步实际通读 [HappyQuokka 原文 §3.2](https://arxiv.org/html/2305.06806v1)：8 层、2 个注意力头，Adam 初始学习率 0.0005、StepLR 衰减 0.9、1000 epochs，训练随机裁取 5 秒、推理 5 秒拼接。实际 loader 每轮抽样次数与公开代码调度细节仍须逐项核对。不能套用 DECAF 的 10 轮预算来称完整官方 HQ，也不能仅凭 1000 与 10 的轮数判断实际训练量；必须核对记录切分、crop 次数与样本呈现。

本日实读[官方当前 train.py](https://raw.githubusercontent.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/main/train.py)又确认：默认 `win_len=10` 与论文 5 秒不同，Adam betas=(0.9,0.98)、eps=1e-9、StepLR step=50/gamma=0.9；每 10 轮验证并同时测试、每 10 轮保存。该入口没有完整 best/early-stop 机制。当前读取不是已冻结实验版本；后续须固定实际 commit 并解决上述差异，**不能直接运行作者 main 的自动测试路径**。

训练中的真实过去包络若属于作者 teacher 协议，明确保留为训练特权输入；部署与模型选择必须报告实际预测历史路径。不能用 teacher/oracle 的验证成绩替代 EEG-only 部署结果。作者论文与公开代码的分歧逐项列出，选择在第一次新训练前作出，不按本轮 VAL 分数决定版本。原生离线未来权限和额外成本单列，不声称全系统样本级因果。

预算按完整原法训练、早停/上限、原 TRAIN 实际窗口与重叠访问核算，不以缩小网络或少量 smoke 替代强参照。报告每阶段唯一数据、目标呈现、更新、参数、磁盘与已有环境可实现的并发。有限工程只解决实际源码/连续拼接/梯度/状态问题；精确矩阵由协调依据真实接口一次冻结后执行，不重复向用户索取已有授权。

## 评估和范围

已有 C、K、T、W、TT、WW 保持冻结。方法开发只用原 TRAIN/VAL，全部结果标为内部探索；旧 test、DTU、ds004408 不重开。新模型按同一预设评分支持给出全 seed、逐人和逐 story 结果，保持相同当前输入的历史对照，区分普通集成收益与历史贡献。所有计算、权重、缓存继续只在 2203；本地只留轻量代码与报告，不修改原 CNN/TRF/stash，不合并 PR。

新一轮强方法比较仍不能自动提供独立 SOTA 结论。SHINE、SDN-Net 等相关工作和测试独立性缺口继续记账；HFFN-ID 的 Mel 重建结果不与本轮一维包络 r 排名。此处不启动这些额外模型、外部数据或新网格。下一正式实验的准入是具体源码/预算和可解释的科学比较，而非对阳性结果的保证。

## 固定源码核对补充

协调随后直接读取官方 HappyQuokka commit `cad9ddc55953a6e5d33609fa63136e65e9f9b853`，并独立核对 Git blob：`util/dataset.py` 为 `1bfecef4bfd518a2835d8fd6c2544f86535a44b4`，`models/FFT_block.py` 为 `5516c9006fffffa1e74d406b665a8aab5089a632`，`models/SubLayers.py` 为 `dfcacc0e4fc3ac8518ef4fe98b24756fee3a5c90`，`util/cal_pearson.py` 为 `b04e2e5f8d992d570a4e9ae1365b5a65cca2dedc`，`train.py` 为 `29c1ab7b49a5e25cc000ff0392b46d97a2fb43e0`。只读公开文本，无作者模块导入、科学数组或 NN。

官方 loader 每轮每条分组记录只随机抽一个窗口；其长度为记录组数量，不是可滑窗数量。若实际输入对应 426 组，B64/drop_last=True 的 1000 轮为 6000 更新、384000 个 crop；这是条件计算，待执行端实际映射核实，不能称全数据完整覆盖 1000 遍。官方 VAL 是连续无重叠切窗并丢弃不足整窗的尾部，原入口平均窗 r；统一 60 秒指标须另明确支持与汇总。

官方 Decoder 是 64→128 核7预卷积、8层前归一化 Transformer、线性输出，**没有 sigmoid**。已见人员 one-hot71 经 Linear128 后加在预卷积输出上。外层 dropout=0.3，但 ScaledDotProductAttention 构造没有传入该值，实际注意力 dropout 默认为 0.1。官方损失为逐窗 `−r + 0.2 L1`，Pearson 分母在开方后加 1e−6。固定 DECAF 的递归模型构造则明确 `g_con=False`，其 HappyQuoka 输出带 sigmoid，外层 dropout=0.6，并有自己的当前预测 min–max 路径。由此三科学角色确实不能以数学等价理由合并；未来结果不得把跨角色差异全归给历史模块。

[官方固定 loader](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/blob/cad9ddc55953a6e5d33609fa63136e65e9f9b853/util/dataset.py) · [官方固定模型](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/blob/cad9ddc55953a6e5d33609fa63136e65e9f9b853/models/FFT_block.py) · [官方固定注意力/前馈](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/blob/cad9ddc55953a6e5d33609fa63136e65e9f9b853/models/SubLayers.py) · [DECAF 固定调用](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/src/models/two_branch_model_recursive.py)。

进一步沿 DECAF 实际入口合成配置：`train_model.py` 的 argparse 默认 `batch_size=64` 会覆盖基础 dataclass 的 1024，因此当前公开命令实际为 B64。Adam 首次更新用 3e−4，随后调用 `OptimizerScheduler.step()`，Noam 学习率直接为 `128**(-0.5) * min(s**(-0.5), s * warmup_steps**(-1.5))`，warmup 为三个实际训练 epoch 的步数；不是固定 3e−4，也不是再乘 3e−4，源码中注释的十分之一因子实际取 1。[实际训练入口](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/train_model.py) · [实际调度器](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/src/train/optimizer_schedule.py)。

协调从原 D29 INPUTS.json 独立复算了 426 TRAIN/70 人/24,297,126 点、49 VAL/2,935,045 点和候选窗口数，见[条件预算回执](../../hq_decaf_interfaces/run01/COORDINATOR_METADATA_CHECK.json)。原最大人员编号为 71，全部 VAL 人员在 TRAIN 中，官方 71 维 conditioner 不必压缩到 70 或 49。回执同时列 0/32 样本 EEG 位移的条件预算，只核算可能方案，**不代表已选择位移或冻结训练**。训练尺度以实际 crop/目标呈现和更新核算，原生与统一开发评分尽可能复用同一选中 checkpoint，不另扩一套训练矩阵。
