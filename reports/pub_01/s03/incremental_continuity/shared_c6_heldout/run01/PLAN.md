# D42：同一共享六专家的既有留出人员评价

2026-12-03，PUB-01-S03_SS07，patient data FORBIDDEN。沿[D42具体协调决定](../../shared_c6_external/run01/COORDINATOR_NEXT_DECISION.md)，D41原图文/结果/归档封存，不据其外部成绩改变模型、权重、norm或lag。当前已完成具体源码、原metadata准入和必要纯合成；**历史准备状态：以下为正式前冻结方案；当前完整结束，见末节和REPORT**。一次实际源审阅绑定后直接唯一launch，不新增真实pilot或人类批准门。

服务器新根 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_shared_c6_heldout_20261203`，正式入口 `input_v02/pub_01_s03_ss07_shared_c6_heldout.py launch`。[PROTOCOL_V02](PROTOCOL_V02.json) SHA256 `1ce42d209ec375b54df652b4a8a3827a0d6d4ccdb646fd4fbde94f158971189f`，48源/依赖与84原输入stamp已绑定。

## 固定对象与历史暴露

原75条/13人test_heldout，原426 TRAIN/49 VAL的record和person交集均空；相对该训练fold是未知人，但曾在round01/D7/D10评分。固定POST-HOC INTERNAL EXPLORATORY，非新盲测、独立确认、个人C6迁移、全未见故事或SOTA。共享模型与D41相同，不将Sparr个人49人的checkpoint用于这13人，不重训练/校准或做权重、seed、lag搜索。普通六专家平均不是新机制，goal ACTIVE。

只读取原75个Sparr处理后EEG、9个原目标及D10对应FT缓存，不开放seen/DTU/外部数组，不跑旧全测试入口。使用原Sparr64通道与TRAIN channel norm，**不套外部128→64模板或全record gain**。原完整heldout phase顺序/offset和48,119 native窗保持；原1172个3840块/4,500,405有效点评分，4630357个共同record点、原所有支持不改。先块内r/MSE→人内所有块均值→13人宏，不改成人内等record/全点pool。

## 缓存、权重与桥接

T为原三seed共享完整FT epoch4+正仿射/Ccap，D10与D41三checkpoint SHA及十项norm/读出pins一致。只用D10 `seed{seed}/test_heldout_latent.npy` FP32[48119,8,192]、`test_heldout_P.npy` FP32[48119,192]，不是pre-FT final_latent、外部45429窗或个人T。原D10完成、RAW_FT/CACHE_BRIDGE及历史独立审计来源已绑定。

旧D10没有历史Z/P gold SHA。本次对六现cache共997,796,352B各hash一次并冻结**当前**SHA/stamp，不能称与历史gold逐字节对比。75 EEG/9目标当前size/mtime必须逐一等于D10原header/stamp，而不是重新采当前stat作历史证明。原共享W已由D41核过实际SHA，本次用其原身份及未变stamp，不无谓重复大payload。

仅重建144,357 native窗的固定FP64 Ccap/Hann；每条record本地首4窗回退，不依phase_offset重新定义。三T全部3516个旧Ccap块r/MSE绝对差≤1e-12后才构造/执行W；失败真实保留、不跳桥/放宽/换来源/自动重跑。T阶段W槽位NaN明确禁止新平均评分，W填齐且全finite后才全12评分。

共享W只用D27 initial三selected epoch76/76/103，原Small150,433参数/eval/CORE4096-halo124，225 model-record一次前向。原Sparr存储可为FP64、长于共同支持，例如首record原[64,60096]/FP64、common59956；薄适配按D29/D30先裁剪common、样本转FP32、再原TRAIN norm、再FP32，不误用D41外部FP32且精确N的存储假设。T读出/评分/W网络数学与原协议不变。

## 规则、预算与必要合成

六T/W单专家、三C_s、T3/W3/C6共12固定物理波形规则；C6对三C/T3/W3五配对，65人差值。9个目标条件组先各人块均值再组内人宏并列实际参与人数；不平均组宏代替总宏，不增加bootstrap、p值或LOFO搜索。C6一系统，不当三seed重复。

| 项目 | 冻结预算 |
|---|---:|
| T重建native / model-record / 新T NN | 144,357 / 225 / 0 |
| 原T完整分数桥 | 3,516块 |
| W model-record / calls / 输入sample-times | 225 / 3,498 / 14,702,775 |
| EEG文件 / 目标唯一文件 / record views | 75 / 9 / 75 |
| 全规则块 / 人 / 宏 / 目标条件组 | 14,064 / 156 / 12 / 108 |
| 五配对个人 / 摘要 | 65 / 5 |
| 七列FP64+bool mask NPY含header | 263,949,549 B |
| CPU / RSS / CUDA / 总wall保护 | 4核 / 8GiB / 4GiB / 1,200秒 |
| 新根 / SATA保留 | 512MiB / 64GiB |

[SYNTHETIC_V01](SYNTHETIC_V01.json)/[真实EXIT](SYNTHETIC_EXIT_V01.json)已通过，worker3562036/UID1012/ticks153509865：D10 segment schema、phase隔离、重复拒绝、非零offset5下的record-local首4回退、FP64存储两种layout/common裁剪/先FP32后norm与手算差0、非等record块数的人/组宏均正确。0科研数组/真实T/W NN/optimizer；没有重复原数学或真实EEG工程。

保留父子自身PID/UID/startticks、numeric import前四核/命名GPU、实际逐阶段计数和真实Popen.wait，无resume/自动重试。全部COMPLETED+真EXIT0后再标量白名单镜像/完整中文报告和图文终验；权重、cache、target、统计/affine参数只留2203，不传Windows或Git。共享T训练/读出与W initial、旧T编码等继承成本非零，当前0T NN不代表未来新record无需T推理，1/2/3/6专家成本区分。

协调预冻全部缓存/原9目标/原T桥及全12规则复算，另首记录T缓存独立代数和三W有限点检，不重做全EEG或加训练。无论正负均完整报告、封存，不以测试分数追加搜索。D42完成不等于整体科研目标完成。

## 启动前V02分组schema订正

协调实际源码审阅发现V01块表写clip字段，而分组筛选读取group，若运行会在收尾KeyError。V01从未正式启动，原源/协议/已通过pure全部保留，不将静态发现写成实际训练失败。V02仅引入实际运行调用的group_summary按b[clip]筛选并统一两处/driver协议V02；六个数学函数AST与V01完全一致。GROUPS.csv继续保留旧clip列名表示目标条件组，不改变输入或分组。

[订正回执](GROUP_SCHEMA_CORRECTION_V02.json)及[group-only模拟](SYNTHETIC_V02.json)/[真实EXIT](SYNTHETIC_EXIT_V02.json)记录补充测试实际通过，worker3563387/UID1012/ticks153567037；同人多record不等块数r=.3/MSE=.4，排除其他规则/目标，组人数2/1。旧schema/归一化/读出合成未重跑，0真实NN/optimizer。V02对旧六cache复用V01当前SHA及未变stamp，不再次hash。科学矩阵、3516桥的原1e-12门、预算和权重保持。正式仍待一次实际V02源审绑定后唯一launch。

## 实际终态

2026-12-03，原V02 supervisor3564995/worker3564998真实EXIT0，3516旧T桥maxr/MSE2.22e-16先过，W225model-record/3498calls全部完成；0新T NN/fit/校准。完整12规则/14064块/156人/108目标组/65配对齐，科学43.876753秒/父45.487488秒。C6 r.172902256463/MSE.280699008812，对五参考r均提高，但MSE略不胜T3；[REPORT](REPORT.md)完整保留所有人/组反例。167012项预冻独立核验及有限3W点检真实PASS/EXIT0，不称全EEG重放；原V1未run/静态schema订正保留，原V02源和协议不变。整体goal ACTIVE，后续只原TRAIN/VAL人口FT成本/接口准备。
