# D41：已授权ds004408上的固定共享六专家迁移

2026-12-03。D40完整矩阵、独立数值/有限EEG点检、三图全文及完整中文归档均已实际通过。D40与D39封存，不再调权/选人或重跑。本决定延续真人既有公开EEG/SOTA goal和ds004408 v1.0.8授权，具体开放下述已合法保存资产的一次固定矩阵，不需再向用户索取相同许可。

## 科学对象和边界

本轮是三原共享FT+Ccap Transformer与三原共享Sea-Wave初始selected的固定集成，独立于D39/D40个人C6。不能将Sparr的个人ID映射到ds004408的同名ID，不开展114个人fit。本轮0新训练、0目标校准、0权重/seed/lag搜索。

全部19人/380条/20片段已经在旧外部实验中查看，因此标为“既有已查看外部数据上的探索性迁移评价”，不称新盲测、独立确认或SOTA。20片段来自同一小说叙述，不是20个独立故事；统计单位最多19人，仍条件于该叙述与既定适配。

## 已实际检查的来源与唯一矩阵

- 原EVALUATION_PROTOCOL SHA5cb28c2cd219c25fc36ed5ea91d92572a9c6b61b0a3ae864a0f1fa5180cc76c5及全部原rows/mask固定。保留原380条processed_EEG、20目标、原128→64模板/坏道/CAR/全record无标签gain/固定lag0，沿用原TRAIN norm；不重新预处理、改变gain、补物理单位或同步声明。该适配离线且使用全record未来EEG，物理增益仍UNVERIFIED。
- 原三CACHE_PATHS已实际只读核对：每seed45429 native的FP32 latent[8,192]与P[192]，原protocol SHA和原完成凭据存在；原T完整FT epoch4及原正仿射/Ccap统计/系数已绑定旧协议。直接用原FP64 Ccap与Hann复原T，新增T NN为0。正式前校核六缓存的旧SHA一次，后复用stamp；不能把metadata存在性说成已经复核payload。
- W只用D27 formal/seed{1024,2026,31415}/initial/SELECTED.pt。协调已实际读取原COMPLETED，三者passed、selected epoch76/76/103，SHA依次171623f3833a1957d930114ad9387cf9ed75edc9ebc4bba92e0e1967a258b406、05665bb30afd3edb76b3c46f3b3d426bb330ddbb3b2c5bcf4f20569b2ae8dc84、86b594815dd1dbcc9f832f0891179c45aa7e21cdfa7fc156779709ae95e119a1。实际字节在本轮freeze核对。不是D9名为W的Transformer读出，也不是个人/全群体FT权重。
- 唯一12输出规则为T_s/W_s六单专家、三个C_s=.5(T_s+W_s)、T3、W3、C6。全部物理波形固定平均，原988块内r/MSE→人内所有块平均→19人宏平均。主描述对比C6对三C及T3/W3五项，95人配对；全12规则及所有反例均报告。可列20原片段描述，不加新的显著性搜索、bootstrap或独立片段推断。
- 三T的2964个原块r/MSE必须先与原Ccap_METRICS逐一桥接通过，门保持绝对1e−12；完整桥接通过后才进入新W推理和新混合评分。原标量字段/次序须按实际旧schema绑定；失败保留，不放宽门或据性能改变方法。

## 精确预算和实现

[协调独立纯metadata几何](COORDINATOR_D41_GEOMETRY.json)：380条共同长度4413567、988块3793445有效点。T仅重建既有136287 native，0新T前向；W1140模型-record、3534次core调用、13830879输入sample-times（CORE4096/halo124）。一次W输出复用全部规则，无重复性能pilot。主表11856块/228人/12宏与95人配对；片段表若列则固定240行。

仅2203独立新根，优先单worker4CPU/一个空闲GPU、RSS8GiB/CUDA4GiB、wall1200秒/root512MiB/磁盘reserve64GiB，均为保护上限而非ETA。七列FP64[T三seed,W三seed,target]+boolmask含NPY头251670599B；旧Z/P和权重不复制，不保存12份冗余波形。必要元数据/代码/标量结果与归档留Windows；信号、预测cache、统计/参数仅服务器。

允许现在完成具体源/协议/缓存身份核验，只有新增适配和固定公式的必要纯合成检查，无真实NN工程或额外试跑。原核心W/目标尺度沿已审计路径复用。源与实际预算一次协调审阅后直接唯一正式launch；不增人类批准门、不自动重试。保留实际PID/UID/startticks/逐阶段调用与成本/真Popen.wait，输入非finite或缺失不删低分记录。

## 独立核验和结论

结果前冻结：全部七列缓存12规则/11856块/228人/五配对与原目标/支持，全部T旧成绩桥接；另固定排序第一条sub001 run01/原首物理3840块的三W首4220core有限原EEG点检，0额外T NN，T该段可直接从旧latent/P用独立固定代数复原。无需重复全部W前向或重做旧外部预处理审计。

共享T继承CLIP/原读出/FT/Ccap，W继承原共享initial的完整成本须分别披露，不把本轮0fit称零训练成本或与个人C6同预算。三旧seed组合只是一套C6，不是三次C6重复。阳性或阴性均完整交付并封存；不得借此在已查看外部集合调混合权重、输入增益、时移或新增训练。方法新意和真正独立SOTA资格仍未满足，goal保持ACTIVE。
