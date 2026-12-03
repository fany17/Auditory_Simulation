# D41：固定共享六专家的既有外部迁移

2026-12-03，PUB-01-S03_SS07内追加run，patient data FORBIDDEN。依据[具体协调决定](../../personal_c6_seen_transfer/run01/COORDINATOR_NEXT_DECISION.md)，现已完成实际源/准入与纯合成准备，**历史准备状态：下述为启动前冻结方案，当前已完整结束，见文末与REPORT**；实际源一次审阅绑定后直接唯一launch，无人类重复批准或真实工程pilot。

独立服务器根 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_shared_c6_external_20261203`。正式入口 `input_v02/pub_01_s03_ss07_shared_c6_external.py launch`，实际[PROTOCOL_V02](PROTOCOL_V02.json) SHA256 `8ee7700fc24ef4781f024017b8189af1a804c59dac897f62063fd3aeda1cb035`。原V01和源原件保留，V02不改变数学、网络、精度、矩阵或门限。

## 科学对象与不变边界

共享T是原三seed完整FT epoch4 + 原正仿射/Ccap读出；共享W仅原D27 initial SELECTED，epoch76/76/103，原author Small、eval/dropout关闭及连续CORE4096/halo124。**这不是D39/D40个人C6的外部确认**，不把Sparr个人ID映射到外部19人，不开展114个个人fit。原19人380条/20片段/988块已查看，结果固定标为“既有已查看外部数据上的探索性迁移评价”，非新盲测/独立SOTA或创新。

只复用既有ds004408 v1.0.8 processed_EEG/20原目标、128→64模板/坏道/CAR/全record无标签gain/lag0和原TRAIN norm；不重新预处理、拟合gain、做目标标定或搜索lag/权重。原gain用整条未来EEG，离线且传导式，物理gain仍UNVERIFIED；模板没有个体电极位置，固定lag0不证明硬件同步。20音频片段为同一小说叙述，不当20个独立故事。

## 原T缓存与门的顺序

六个原FP32缓存每seed为latent[45429,8,192]/P[45429,192]，共942,016,512B，**V01已按CACHE_PATHS实际SHA各核一次**。三W选中权重也已按原COMPLETED实际SHA核对。V02要求这些文件未变stamp并绑定V01协议，不重复hash。旧cache不复制、不修改、不删除；本轮新增T encoder/head NN为0，但固定FP64 Ccap与Hann的重建计算单列。

按原380行offset/count重建三T，逐原2964块r/MSE绝对差≤1e-12，所有桥接完成写T_BRIDGE后才导入/构造W并开始新W前向。失败保留，不放宽门、删块或换T来源。T阶段自身七列cache中W槽位为NaN并明确禁止评分；全部T桥通过后仅在本轮新cache写入W，最终全列finite后才评分。原目标/支持不重新选，380条全部保留。

六单专家、三条C_s、T3、W3、C6共12规则，先平均物理波形再原块r/MSE→人内块均值→19人宏。五个C6对三C/T3/W3配对，95人差值；20片段表为描述，不加统计搜索/CI/bootstrap。C6为一套六专家系统，非三独立seed重复，不作与个人C6的同预算排名。

## V01→V02输入身份补充

V01纯合成已真实EXIT0（worker3557045/UID1012/ticks153319276），0科研数组/真实NN/optimizer。原冻结readout拆分/密集式最大差4.44e-16、Hann恒等1.93e-16、C6均值恒等1.11e-16；mask先行、人宏、partial-W NaN禁止评分及NPY字节公式均通过。

协调指出旧T缓存所对应的380个processed EEG/20目标须按原协议逐SHA绑定，不能仅采新stat。因此保留V01所有原件，V02仅driver增加400个原文件**各一次实际SHA**、再复用未变stamp；run仅替换STARTED/COMPLETED两处协议名为V02，synthetic字节逐位不变，静态实际核对见[SOURCE_BINDING_AMENDMENT](SOURCE_BINDING_AMENDMENT_V02.json)。400项实际核验已通过，无新归一化/信号处理/评分/NN或优化器，不重复数学合成。

## 预算、资源与交付

| 项目 | 冻结预算 |
|---|---:|
| 人 / record / 目标唯一文件 | 19 / 380 / 20 |
| 原完整3840块 / 有效点 | 988 / 3,793,445 |
| T重建native窗 / model-record / 新T NN | 136,287 / 1,140 / 0 |
| W model-record / calls / 输入sample-times | 1,140 / 3,534 / 13,830,879 |
| 12规则块 / 人 / 宏 / 片段行 | 11,856 / 228 / 12 / 240 |
| 配对个人 / 摘要 / 原T桥行 | 95 / 5 / 2,964 |
| 七列FP64+bool mask，760个NPY含header | 251,670,599 B |
| CPU / RSS / CUDA / 总wall | 4核 / 8GiB / 4GiB / 1,200秒 |
| 新根 / SATA保留 | 512MiB / 64GiB |

44源/依赖及400已按旧SHA核过的输入绑定。target只打开20个唯一文件、380个record view；W各record仅一次EEG读取，三seed复用同一规范输入。原共享训练/cap选点、T的CLIP/head/FT/Ccap及旧Z/P提取成本均继承，0新fit不记为0总成本。限额是保护，不是ETA；不新增真实pilot估时。

唯一fresh运行、无resume/自动重试，保存父子PID/UID/startticks、import前四核/命名GPU、阶段计数及真实Popen.wait；正常退出竞态/异常wait证据沿已审计路径。全部COMPLETED+真EXIT0后白名单镜像标量表/静态图和中文报告，所有PT/NPY/NPZ、target、波形与参数只留2203。协调独立全缓存/目标/12规则复算，另预定首record三W首core及旧T缓存固定代数点检，不额外T NN或全W重放。

完整矩阵阳性/阴性都封存，不因已查看外部成绩追加增益、lag或权重搜索。整体科研goal保持ACTIVE，独立SOTA资格和方法新意仍未满足。

## 实际终态

2026-12-03，原supervisor3558912/worker3558915真实EXIT0。全部2964原T桥maxr1.11e-16/MSE0，先通过才新W一次1140model-record/3534calls；0T NN/fit/校准。12规则11856块/228人/240clip/95配对齐，科学wall75.423104秒/父wait77.071332秒。共享C6 r.197086998821/MSE.170116693478，但不胜W3的MSE.169263062609，相对W3有10/19人r负；[完整REPORT](REPORT.md)保留全部反例。预冻独立全缓存/有限三W点检真实PASS/EXIT0，不声称全EEG重放或个人C6外部确认。原科学源和协议不变，goal ACTIVE，下一仅旧test_heldout元数据接口。
