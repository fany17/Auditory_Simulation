# D40：固定个人C6的旧test_seen同人跨记录复核

2026-12-03。科学矩阵依据[D39后的实际协调决定](../../fixed_multiseed_waveform/run01/COORDINATOR_NEXT_DECISION.md)。本轮是PUB-01-S03_SS07内的追加run，patient data FORBIDDEN。**历史准备状态：下述为正式启动前的冻结方案；当前已完整完成，终态见末节与REPORT。** 不重复索取用户许可，不新增真实数据pilot。

唯一运行根为2203 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_c6_seen_transfer_20261203`，入口 `input_v01/pub_01_s03_ss07_personal_c6_seen.py launch`。协议[PROTOCOL_V01.json](PROTOCOL_V01.json) SHA256 `38446980cf8bd25f53087671d1b2ddef4d0681050fe973cb79775c097b136a49`；源、原模型/读出统计和receipt共334项实际hash绑定，288个个人selected checkpoint已在prepare各核一次实际SHA，再用原stamp作运行准入。原EEG/目标只绑定已有路径与size/mtime，不新增大数据内容hash流程。

只读取原69条test_seen中与现49名个人模型相交的48条，缺sub-001；不读另外21条、test_heldout、DTU、ds004408或其他外部数值。它们的记录ID及EEG路径均未进入当前426 TRAIN/49 VAL，但旧测试已在早期研究评分。因此全新结果固定标为 **POST-HOC INTERNAL EXPLORATORY**，不称盲测、独立确认、新人员泛化或SOTA。

原69条phase顺序及native192总窗36,573保持。当前48条共24,963保留native窗；保留各自原phase_offset，原global64形状/槽位零填充，绝不为填充读其他人。D29 `predict_record`唯一接口变化为显式传原phase总窗，避免其原VAL常数30,500；原192/96/Hann、首4窗Ccap回退、FP32原模型/FP64 Ccap-Hann不变。W保持CORE4096/halo124连续eval与原FP32路径。原TRAIN通道norm与原seed仿射/变换/尺度不重拟合；所有dropout关闭。

12输出规则是T1024/2026/31415、W1024/2026/31415、三条C_s、T3、W3、C6。同一次六专家输出复用于全部评分，无训练、标定、epoch/seed/人/混合权重选择。C6对三C及T3/W3共五个固定配对、240个人差值；不新增bootstrap或显著性方案。原三C分数均值只作标量参考，C6是一个六专家系统，不是三次重复。

48个EEG文件和5个唯一目标文件，逐record各访问一次，共48次EEG和48次目标访问。原mask的596个3840块/2,288,592有效点保持，先块内r/MSE、再人内块均值、再48人等权。五story人数22/4/7/6/9，人与story混杂；26人的个人TRAIN含对应audiobook_2/10 family，不能称全来源未见。常量预测r记0并保留诊断；非finite或原目标规则异常立即失败，不删人/补人。

| 项目 | 冻结预算 |
|---|---:|
| T模型-record / W模型-record | 144 / 144 |
| T调用 / 输入native窗 / 保留窗 | 1,314 / 83,991 / 74,889 |
| W调用 / 输入sample-times | 1,800 / 7,623,909 |
| BLOCKS / PEOPLE / RULES / STORIES 行 | 7,152 / 576 / 12 / 60 |
| PAIR_PEOPLE / PAIR_SUMMARY 行 | 240 / 5 |
| FP64七列波形+bool mask NPY | 137,063,487 B（2,404,407原record点） |
| CPU / RSS / CUDA / 总wall保护 | 4核 / 8GiB / 4GiB / 1,200秒 |
| 新根上限 / SATA保留 | 512MiB / 64GiB |

缓存仅服务器保留48条 `[N,7]` FP64（列T三seed、W三seed、原target）和原bool Hann有效mask、manifest/块坐标；不保存12列冗余预测，不回传权重、目标、波形或cache。原训练继承仍为D29个人T、D27个人W及其完整上游，不能把0新增fit写成零总训练成本；C6相比单seed C的六vs两专家推理成本必须披露。

[SYNTHETIC_V01](SYNTHETIC_V01.json)与[实际EXIT](SYNTHETIC_EXIT_V01.json)已完成：mock总83窗下64+19批、原槽位零填充、首/跨批/尾批与独立直接取窗逐位一致，C6平均恒等误差1.11e-16，mask先行、非等块人宏、常量/NaN处理均通过；0科研数组读取、0真实专家调用、0optimizer。它证明薄接口，不替代真实EEG→NN核验。父子PID/UID/startticks、数值import前CPU/GPU、实际调用计数和真实Popen.wait均保留；fresh-only，失败不自动重试。

完整COMPLETED及真实EXIT0后才生成标量结果和图文/白名单镜像；独立审查由协调负责全缓存12规则及预定首记录有限原专家点检，不重复全量NN。阳性/阴性均全量报告，不能依据测试结果继续调参。整体科研目标仍ACTIVE，普通六专家平均不自动构成方法新意。

## 实际终态

2026-12-03，原唯一288模型-record/48人全部完成，12规则/7152块/576人/60story/240配对齐全。原worker3554024和supervisor3554021真实EXIT0，科学wall37.579458秒，0optimizer/新校准/其余21或外部读取。C6 r0.217269384528/MSE0.266400897174，对预定五参考整体r均提高/MSE均降低，个体及story反例在[REPORT](REPORT.md)完整保留。预冻独立全缓存/有限六专家首块核验真实PASS/EXIT0；不称完整288专家NN重放或独立新盲测。原协议与源保持不变，goal ACTIVE。
