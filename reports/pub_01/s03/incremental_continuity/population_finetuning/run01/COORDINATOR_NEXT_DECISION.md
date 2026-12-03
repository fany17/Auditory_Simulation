# D44 唯一执行决定：直接长窗 EEG 表征与联合声学监督

2026-12-03。依据用户持续执行性能/SOTA goal、授权2203计算及协调/执行互报的决定，批准下面唯一六fit矩阵的实现、固定特征提取和有界工程。实际源/特征回执/工程与预算经协调一次核对后，执行者直接完成正式训练，不再索取人类重复许可。此为协调科研选择，不冒称人已逐项审定新架构，也不承诺阳性或投稿达标。

D43 已实际完成、独立数值和四图全文终验；原pat5/结果冻结。D44是另一个从头训练的候选，不延长D43。已有C6性能候选、旧test/外部及其他节点不动。

## 单一问题与明确网络

执行 [COORDINATOR_LONG_WINDOW_SPEC](COORDINATOR_LONG_WINDOW_SPEC.md) 的 L_E / L_EM 两角色及逐层约定，seed1024/2026/31415，六fresh fit。该SPEC原稿SHA `a7ab71a01581edce55d0fdff3bbf4b937997259a625bdd68acaaff9652bcd143` 保留；本文补全其待定项并提供实际执行授权，优先于其中“仅接口”的历史阶段句。

这是参考公开SHINE结构的自写适配；当前无作者代码，论文参数及不同数据/目标规范/评分不能冒称等价。预计L_E628131、L_EM632001，实际清点并列活跃参数。此处只检验长窗结构内增加Mel监督，不把长上下文或联合任务本身当创新。先获得完整性能证据，再决定是否有值得研究的方法增量；不加第三架构或超参网格。

## 固定数据与新增特征

仅原426TRAIN/49VAL及其46个合法既有48k单声道FP32音频。实际来源/零触发/坐标和完整长度已由[接口事实](LONG_WINDOW_AUDIO_INTERFACE.md)及其机器几何核对；沿已用publisher nominal j/64坐标，不声称硬件同步已证明。不新下载，不用被旧流程覆盖的stimulus_sr=64，不改既有64Hz EEG、envelope、lag、cohort、mask。

同一唯一story只提取一次：48k原音频、win_length=n_fft=1200、periodic Hann、hop375，center零pad600，未归一FFT的一侧abs²功率（不额外倍增内侧bin），10带/0–5kHz/Slaney频率映射与面积规范/no-log。128→64 Hz固定polyphase1/2，显式41-tap firwin(cutoff=.5, Kaiser beta5)对称FIR、constant0边界与延迟补偿，保留t=0；不加后验clip或音频增益。框架外独立合成需验证时间原点、首中尾边界与实际帧数，保留滤波可能微负值及最小值，不将非finite当零。

固定M128=1+floor(L/375)、M64=ceil(M128/2)。metadata已证明46个M64覆盖每条原N，故不得因Mel缩短原N。预计唯一FP32特征105,922,880B（另计npy header）；不按475record复制存盘。新root内保留Mel来源/参数/原音频当前SHA一次、特征SHA及样本时刻映射；后续仅未变stamp复用，不重复hash原8GB。提取时实际核fs/shape/dtype和CRC/finite及前后stamp，与旧元数据不符先报具体事实，不自动替换数据。

EEG复用原TRAIN-only通道统计。包络和10个Mel各新增统一TRAIN均值/标准差，用426record训练窗口覆盖并集前缀计权，每record每点一次（重复story按实际record重复权重），共24,107,520点；不按窗口重叠重复计统计，不读VAL参与拟合。两角色共享包络规范。统计与逆变换仅2203。共同训练目标float32，原物理目标和评分float64。所有VAL目标只用于既定验证，绝不以其record均值/方差构造预测。

## 唯一训练与选点规则

窗1920/hop960，原record内构造；每seed/epoch NumPy SeedSequence([seed,44,epoch])产生一次完整无放回排列，两角色共用，独立于模型/dropout随机流。24686窗，B8尾6，每轮3086更新；每fit固定60完整轮，不早停、不追加轮数。共1,110,960正式更新/8,886,960窗/EEG与包络各17,062,963,200采样时刻呈现；joint另外85,314,816,000 Mel标量呈现。没有个人参数、预训练teacher或旧权重热启动。

FP32、无AMP、matmul与cuDNN TF32均关。AdamW lr3e−4、wd.01、betas(.9,.999)、eps1e−8；全局L2梯度clip5且先拒绝非finite。ReduceLROnPlateau(mode=max,factor=.5,patience=2,threshold=0,threshold_mode=abs,cooldown=0,min_lr=1e−7,eps=1e−8)，每epoch验证后step。两臂都仅按原49人宏envelope r挑最早严格最大，候选epoch0…59，记录末轮；不用Mel成绩选点。

每窗/输出采用平滑PCC：中心化后cov_mean / sqrt((var_pred+1e−8)*(var_target+1e−8))。常量预测仍保留真实目标方向梯度，不以where将其截零。L_E损失1−r_env，L_EM为该项加十Mel平均1−r；总损失=fused+.1local+.1context。固定常量目标与非finite边界及梯度用独立合成核验，不冒称这处数值细节与缺失作者实现逐位一致。

公共骨干和三个envelope输出通道在同seed完全相同初始化；Mel额外参数用隔离随机流，不能消耗公共训练随机流。完整参数/梯度活动和各目标监督量披露，不虚构严格同参数/同算力。

## 部署、尺度和固定比较

每record从0起完整不重叠1920窗，真尾用最后一个完整窗仅取尚未覆盖的后缀，不改此前输出。不跨record，不对新预测做Hann混合；仍在原752块/2,887,631个正支持点上，块→人→49人等权评分。30秒整窗上下文可见未来，不能称实时因果或与旧3秒网络同时间权限。

独立[整数几何](COORDINATOR_LONG_WINDOW_GEOMETRY.json)已核：每次VAL1560输入窗/212个record内B8调用/2,995,200输入点；完整360pass为561600窗/76320调用/1,078,272,000点，包含真尾但尾不影响原主评分块。无需额外起点或最终重放：同次验证保存selected/last的包络三分支缓存与完整轻量指标；选中/末轮权重、缓存与epoch绑定，原子保存，旧有效bank提交前不覆盖。

六个selected各一次TRAIN部署全426record，合计77370窗/10662调用/148,550,400输入点，做每模型唯一的全局正仿射OLS（共六解），拟合支持为完整TRAIN原N；该额外监督点/推理/标量拟合成本单列。若方差退化或斜率非正，明确CALIBRATION_FAILED、保留未标定结果且不换方法/搜系数。正斜率必须核r不变；原始与标定MSE同时列出，不用人/故事/VAL系数，末轮只报告原始尺度与r，不偷用其目标再拟合。

两条预定附加规则：L_E三seed、L_EM三seed的选中正标定物理波形等权平均，0新NN/权重搜索；若任一所需标定无效，完整标记对应规则不可用。分支和gate只作同一已训练模型的描述，不声称独立消融。逐seed完整主结果优先，对比现有同支持共享T/W、个人T/W/C，以及最强固定C6；适配、专家数、时间权限及成本分开，不把战胜较低共享W写成超越当前最强baseline。

## 数值执行与资源

唯一新服务器root建议 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_joint_acoustics_20261203`，本地 `reports/pub_01/s03/incremental_continuity/long_window_joint_acoustics/run01`，代码自有 `scripts/pub_01_s03_ss07_long_window_*`；不覆盖任何原数据/旧源码/规范/结果，不在2203运行Git。

先保存本次实际源/配置/输入身份，生成固定Mel与统计并做必要合成；许可仅这一步和最多每角色2个TRAIN丢弃更新（合计≤4），全B8与真尾B6各一次。工程只TRAIN，不做VAL性能pilot，不能成为正式起点。允许纯合成检查共享初始化、独立损失梯度、loader/拼接/归一化隔离/有限数值和真实B8资源；不再扩多个候选或反复真实工程。实际回执后协调集中核源码/统计与资源一次，写绑定review后唯一正式队列直接启动。

拟合两卡各1worker/4CPU；准备及每worker RSS16GiB、CUDA20GiB、GPU至少4GiB物理余量、SATA留64GiB；新root8GiB（12个selected/last三包络缓存FP64载荷845,292,960B），fit24h/queue96h仅保护不是ETA，实测工程吞吐后只核这些保护够用，不按性能扩预算。每fit所有60轮账本和真实Popen.wait退出齐全；fresh-only，任一正式中断报告具体身份/保存状态，不能静默重复或伪称续训等价。

模型/规范/特征/系数/预测数组始终服务器only，Windows轻量。协调在新结果前固定必要独立评分与有限前向/特征点检范围；不过度重复上游全审计。全矩阵结束交完整中文解释、seed/人/story反例、训练曲线、真实成本、失败及独立核验边界。D44仅探索性开发；本轮性能是否提高、是否支持后续方法研究，均由真实结果判断，goal不因准备或technical PASS完成。
