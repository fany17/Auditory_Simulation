# D44 完整六fit长窗口联合声学监督

2026-12-03。依据D43后实际COORDINATOR_NEXT_DECISION授权，历史准备状态为实现/固定提取与≤4真实丢弃工程；当前已正式运行，见末节。PUB-01-S03_SS07内同一研究主线，patient FORBIDDEN；2203唯一科学计算，原426TRAIN/49VAL/64Hz预处理EEG/envelope/752块不变，旧test/外部关闭，D43封存不重建。

两角色L_E与L_EM各三seed1024/2026/31415，公开SHINE启发自写适配，无官方源码/创新或论文参数等价宣称。公共627744参数/三env头初始化完全配对，活跃L_E628131/L_EM632001，相差3870/与论文64ch差576。depthwise乘数2按同输入channel reshape[B96,2,T]成value/gate；所有初始化用CPU default_generator+fork，额外Mel流seed+440000不消耗公共CPU/CUDA状态。

既有46个原48kFP32单声道NPZ各一次提取。1200周期Hann/n_fft1200/hop375/zero-centered600、一侧未归一absFFT²无倍增、Slaney频率+面积10带0–5k/no-log；显式41tap firwin(.5,Kaiser5)相位补偿1/2，负值保留。M128=1+L//375、M64=ceil(M128/2)均覆盖原N；原文件当前SHA仅一次，之后stamp复用。TRAIN target统计仅426record的全1920/hop960覆盖并集、每点每record一次，共24107520点，env+10Mel均值/std，VAL不拟合。数据及规范/系数仅服务器。

60完整epoch、shuffle SeedSequence([seed,44,epoch])、B8/尾6，两角色同排列；每fit185160更新，合计1110960。FP32/无AMP/TF32均关；AdamW3e−4/WD.01/betas.9,.999/eps1e−8，有限梯度后clip5；ReduceLROnPlateau max/.5/pat2/threshold0abs/minlr1e−7。平滑PCC mean-cov/sqrt((varp+1e−8)(vary+1e−8))，env+mean10Mel、fused+.1local+.1context，不截零常量预测梯度。最早严格49人宏env r选点，候选0…59，无−1/额外earlystop，保留selected/last与三branch物理env缓存。

每record0起1920不重叠、真尾用[N−1920,N)仅接后缀，不跨record/加Hann预测混合。VAL每pass1560窗/212calls/2995200输入点，360pass76320calls/1078272000点；主原752块2887631点全保留。六selected各一次完整TRAIN部署12895窗/1777calls，仅原fullN24297126点拟合一个全局正OLS，合计77370窗/10662calls/148550400输入点；每record同次保存FP64 fused预测，共1166262048B加header，供独立0NN OLS核验。非正斜率或退化标CALIBRATION_FAILED并保留raw，不能换系数/方法。两角色各三seed等权物理校准波形平均只缓存算术，无新NN/权重搜索。

两卡各一worker/4CPU，RSS16GiB/CUDA20GiB/GPU至少4GiB余量/SATA保64GiB，新根8GiB；fit24h/queue96h为保护非ETA，按唯一B8/B6工程实测核上限。fresh-only，不支持自动恢复或静默重训，CURRENT保存只作证据。selected/last三env FP64有界两last/两bestbank，原有效bank在原子CURRENT提交前不覆盖；完整norm、参数、pred留2203。源/特征回执/工程与实际budget经协调一次核对后直接六fit，用户既有授权不再重复确认。

当前6runtime source为long_window_joint/model/features/data/engineering/train；先完整固定冻结再启动features，必要合成不读信号；4真实工程仅各角色B8与末B6各一次，无VAL pilot、从不热启动正式模型。所有失败/原源/真实Popen.wait留痕，不放宽门或追加工程。

## 已执行准备与工程

原input_v01/协议d28106a1完整冻结后，46个原音频固定提取/统计实际完成，FEATURE worker3646339真EXIT0（87.898秒），TRAINTARGET count24107520/11通道constant0、VALstats0。三组独立特征合成最大差Slaney3.90e−18/FIR4.44e−16/完整链0；3470207个滤波负值原样保留。特征payload105922880B/实物105928768B，规范值不回传。

ENGINEERING worker3646747真EXIT0（24.478秒），仅L_E/L_EM各B8和B6两更新，总4，VALreads0，状态明确丢弃不作正式起点；实际参数628131/632001、共同初始化SHA一致，最大CUDAreserved8692695040B/RSS1913106432B。必要pure含独立PCC梯度max5.68e−14、随机流不消耗、同channel gate sentinel、真尾拼接与sampler全部通过。代码和原数值门不改，不再增加真实工程。

FORMAL_BINDING已写，完整bank/六TRAIN fused/规范/原子临时预测上界4029284592B<8GiB；首B8冷耗时0.43955s×185160仅粗上限投影81387秒，非ETA，其他三步0.020–0.038s，24h/96h保护保留。历史准备时正式尚未启动，后已按bound review实际launch；所有载荷/权重/参数仅2203。

## 历史实际运行：D44 ACTIVE

已按唯一input_v01正式launch，父3648589/UID1012/ticks158422109。两初始worker为L_E1024=3648596/t158422123（CPU0–3/GPUbe77）及L_EM1024=3648597/t158422131（CPU4–7/GPUcd05），自身PREIMPORT/STARTED与实际/proc一致。各完整475record cache，载荷E7,080,364,460B/EM8,169,651,300B，共同初始SHAcd80e7fb同原工程且重新构造、没有丢弃state热启动。2026-12-03 23:35（Asia/Shanghai）的启动阶段观测记录E8000/EM7500真实更新、epoch2进行中，maxGPUreserved8.623/9.590GB、RSS低2GB，root无FAILURE；未读中途r作任何准入/预算修改。详见PROCESS.json及LAUNCH_OBSERVATION_V01.json，原protocol d28106a1/formal_binding60420e21未改。

此为启动阶段历史快照：当时两卡按固定队列继续、训练未完成；实际终态见下节。独立审计在结果前冻结，由协调在完整COMPLETED+真EXIT后执行，执行者不重复NN/拟合。以后只报告异常、实际阶段或完整结果，不重复启动或追加新研究范围；旧test/外部关闭，goal ACTIVE。






## 当前终态：D44完整结束，目标仍ACTIVE

2026-12-04。原唯一队列六fit全部60完整轮/每fit185160更新，1110960正式更新，6真Popen.EXIT0、FINALIZE_EXIT0、rootCOMPLETED/EXIT0及SUPERVISOR_EXIT passed齐全。预冻独立审计真实PASS，限定140255检查、规范/六OLS/全选中与末轮评分及12 B8 NN有限点检，详见COORDINATOR_NUMERIC_REVIEW。E/EM三seed平均r.191921216/.190322723；固定E3/EM3 r.210276517/.206270178，均低强C6。完整REPORT/REVIEW/六图/15张表已落，进入全文实际终验/精确提交/归档；无新增训练或额外性能矩阵，旧test/外部关闭，不冒称目标完成。
