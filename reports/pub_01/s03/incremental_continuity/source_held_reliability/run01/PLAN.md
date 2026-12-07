# D33实现与预算

当前状态（2026-12-02）：**D33完整矩阵已完成并真实退出0；SS07及持续goal仍ACTIVE**。297专家/16,936,359更新、18门控/12,600更新及全部90规则已产出，完整结果与成本见[REPORT](REPORT.md)，[真实总退出](results/SUPERVISOR_EXIT.json)。原supervisor1742077及evaluator3418796均已退出，不重启本轮。K仅有极小开发增益，H未建立历史贡献，不能称SOTA。

历史启动（2026-11-30）：冻结代码/协议提交推送 `8c2c327`；唯一launcher PID1742060、supervisor PID1742077（UID1012/startticks131229983）。当时已确认8名worker四核绑定并更新；原始独立复核见[启动观察](COORDINATOR_LAUNCH_OBSERVATION.json)。T仅允许新建训练，恢复继续禁止；三项W_INITIAL随后明确修订至24h，其余fit原12h，详见资源回执和最终成本。

以下为启动前制定的方案与工程历史。科学矩阵以[协调决定](COORDINATOR_DECISION.md)为准：唯一既有D24 fold0，297专家固定末轮（W initial77、W个人14、T个人3），18个HELD/IS来源K/I/H门控固定5轮，FULL/HELPER部署和干预共90条seed级评分。不运行其它分折。

四个执行源为scripts下 `pub_01_s03_ss07_source_held.py`、`_core.py`、`_evaluate.py`、`_launch.py`。2203新根 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_source_held_reliability_20261130`。原D24/D27/D29/D30/D31只读，无新下载、旧test、外部或患者数据。

专家的实际迭代器必须排除共享426条中的整个held族。固定77/14/3轮、末轮，不读校准/VAL决定早停、回退或追加轮数。原学习率调度prefix仅按实际每轮窗数构造。T继承fold FT、affine、Ccap及通道统计，原物理native192/Hann监督不变；W从头共享训练。两模型共用相同282条的折内通道统计，三seed数组精确相等后才能共用功率。

顺序严格为：297专家全部保存/真实退出→85条CAL HELD预测及IS缓存对齐→18个门控及统计/个人CAL alpha全部冻结→49条VAL HELPER预测→90规则统一评分。IS复用D31同模型预测/目标，但功率重算为fold0；FULL复用D30六模型物理缓存。CAL/VAL的T全phase global64位置及补位保持原坐标，W原CORE4096/halo124。不得在所有门控冻结前打开VAL数组。

新增专家16,936,359次更新；18门控12,600次，正式总16,948,959。门控每轮8938窗/140batch/尾42，名义4,576,256点、实际4,576,127有效点。18×5轮名义411,863,040点、有效411,851,430点；I统计4,591,702点，H真实历史统计4,591,617点，85个首有效点缺历史置TRAIN均值；未监督有效尾15,575点。全部按记录几何纳入，不据输出剔除。

一次专家推理预算（三seed）：CAL T/W各255模型记录，T2478calls/158592输入窗/143241保留窗，W3480calls/14,587,656输入sample-times；VAL T/W各147，T1572calls/100524输入窗/91500保留窗，W2256calls/9,328,167输入sample-times。CAL/VAL新EEG与目标分别85/49次记录读取，共用功率仅计算一次；IS/FULL无新专家推理。

每个专家只留一个CURRENT恢复状态（网络、Adam、调度、RNG、游标/累计访问、成本），每2048更新及完整epoch/最终保存。原子写入需要一份临时状态，纳入预算；不保留best或重复FINAL。新原子写入替换只作用本轮CURRENT。无自动重试或低分延长；工程错误恢复必须核状态并单列额外/未提交尝试成本。原旧文件不删除。

8名worker上限，四核/人，RSS32GiB/人及256GiB合计。每卡最多4名且按stage CUDA上限求和并保留4GiB；W initial12GiB，W个人2GiB，T个人3GiB，评价8GiB。根16GiB、SATA保留64GiB；完整矩阵冻结保守8,863,494,197字节，包括恢复状态、8个原子临时副本、HELD CAL/HELPER VAL六预测+目标/mask、共享功率、工程/小门控/日志。无新latent或标准化EEG文件；RAM释放不删除文件。当前可用量仍需启动时复核，不把93worker-hour估算当日历承诺。

有限工程仅保留TRAIN，独立目录/权重不转入正式。V01原源/协议/失败保留：W两阶段2步后保存、重新构造恢复下一步的网络/Adam/调度/RNG/loss全部位相等；T严格检查失败，两个独立诊断均显示网络/loss/RNG/调度精确，仅head.0.weight的Adam exp_avg最大2.91e−11、exp_avg_sq4.44e−16差异。尚在定位，不能称原严格恢复门已通过。V01含三阶段9工程optimizer更新，两个诊断各1，累计11；这些不计正式预算。

V03诊断又1更新，证实加载瞬间网络/Adam/调度/RNG全位相等。按协调明确预定的新准则，V02再且仅再执行1次下一步：仅float32 Adam运行矩允许逐元素 `abs(a-b) <= 4*eps32*max(abs(a),abs(b)) + 4*最小正subnormal`，其它结构、step、超参、网络、loss、RNG、调度仍精确。实际仍失败：head.0.weight的exp_avg为24/256元素有差，最大绝对2.910383e−11、相对9.073815e−6/103ULP；exp_avg_sq为33/256元素有差，最大绝对4.440892e−16、相对1.428922e−6/17ULP。其它全部指定精确项仍通过。不能把绝对误差小等同该相对门通过，也尚未定位到某个cuDNN核。累计工程更新13，正式仍0。

V01协议/source保持在原input目录，V02另有input_v02/PROTOCOL_V02/FROZEN_V02。V02的 `T_RESUME_CHECK_V02.json` 实际 `passed=false` 和真实 `ENGINEERING_EXIT_V02.json exit_code=1` 为准；其acceptance字段错误固定为PASS_WITH_LIMITATION属于显示标签bug，不改变失败。原矩/重放矩保存在2203 `T_RESUME_MOMENTS_V02.pt`，SHA `405a22e3b61a058c41638900921a937056e258992f6a225cfe71bedd72689e7e`，禁止回传。轻量完整38文件证据包 `preflight_evidence_v01_v02.zip` 339645字节，SHA `dd3fd8fb9488e515582dff839c4144c43a53c69d216cda7579a7b358da6cd3c4`，只含JSON/log/源，不含权重、矩数组或信号。

当前不追加同类真实NN检查，不改正式优化器/精度或自行放宽门，由协调据保存状态审定实际工程处理。最终需要协调端独立审阅实际源/协议/工程，再启动唯一全矩阵。轻量本地镜像不得含CURRENT、EPOCH_STATE、FINAL_GATE、NPY或部署参数；只留路径/SHA、预算/标量表、代码和报告。最终再独立核所有终点/访问/成本与缓存数值，技术PASS不代替科学增益。

## V03运行边界落实

协调已审定：T保存状态可作证据，但逐步恢复等价未通过，因此正式T仅允许从D24冻结起点新建，不开放T resume。driver在导入数值模块前、core.fit第一条语句在加载状态/NN前分别拒绝T恢复。若T中断，停项报协调，不自动恢复、不丢弃尝试后重跑。W保留已实际通过的显式、另行注册恢复路径；队列本身无自动重试。失败不改写为通过，原训练算术/精度/终点不变。

V03实际协议SHA `504c963102480c46e73369b08b62810ac9cf71b8f31b3e95d427d5f684a804c2`，四源在2203 `input_v03`。ENGINEERING_V03 SHA `d1746fa40df2b11db05483f57c95a767423dda966c651322398bfe2b7cc6eb2b`，`fresh_start_ready=true / T_resume_allowed=false / T_continuation_passed=false`。本次0新NN/optimizer，累计工程13次；拒绝路径检查、三seedfold通道统计位相等、并发原子rename消失文件忽略且其它权限错误传播的stdlib检查通过。tree_bytes只容忍已消失文件，8名并发原子写入空间仍完整预留。

V03允许准备干净正式训练，不代表T恢复门通过或任何科学增益；原V01/V02源/协议/失败与矩状态均保留。正式启动须由协调实际源/预算审阅写入EXECUTION_REVIEW并绑定本协议与工程摘要SHA。
