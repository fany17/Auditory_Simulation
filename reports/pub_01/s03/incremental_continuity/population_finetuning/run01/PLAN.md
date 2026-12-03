# D43 Sea-Wave完整群体FT

历史准备状态（2026-12-03，后附实际运行态）：唯一三fit科学矩阵已审定，实现/必要纯合成获授权；正式fit尚未启动。执行根 `server2203:/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_population_finetuning_20261203`，本地仅轻量源、路径/标量和报告。父任务PUB-01-S03_SS07、patient FORBIDDEN；不另建科研问题或新节点。

原纯合成执行源入口 `input_v03/pub_01_s03_ss07_population_finetuning{,_train,_synthetic}.py`。复用原D27 input_v04 data/model/train原语、作者源、原norm、426TRAIN70人和49VAL752块。三共享initial SELECTED固定1024/2026/31415、epoch76/76/103，正式前逐块r/MSE绝对1e−6起点桥；保留原D27 precision（matmulTF32 off/cudnnTF32 on），不额外共享VALpilot。

完整512/hop6/B8原顺序监督，FT .8MSE+.2负Pearson/eps1e−5；AdamW lr1e−5/baseWD.01、原10/1.2/cosine调度同时缩放WD，dropout.65。每轮4,013,433窗/501,680更新，30轮/pat5/−1候选；49人先块后人宏r严格增加选点，相等保留旧点。上限45,151,200更新、93VALpass、69,936 calls。保留−1/best/last及逐轮、人、块成本，不称论文精确复现/公平同算力/SOTA。

完整475record FP32 GPU缓存每worker7,080,364,460B，不物化全窗。每worker4CPU/CUDA12GiB/RSS8GiB；先两GPU各一项，完整缓存及100正式更新、身份和资源满足才准入第三。fit240h/queue504h为保护界，root512MiB、SATA保留64GiB。只存CURRENT/SELECTED/FINAL、标量和有界VAL缓存。两last和两best轮换bank始终保留CURRENT引用的有效预测，避免中断后错配；各seed四bank（3seed约282MB）+并发临时约70MB+当前双写上界96MiB及部署权重3.86MB，仍在512MiB内。不额外复制所选/末轮波形，最终cachemanifest绑定具体bank/SHA/49record顺序。

CURRENT网络/Adam/scheduler/RNG/epoch和step/完整history/best/stale/访问集合与计时每2048步及轮末原子保存；next_epoch与last_completed_epoch分开。恢复只原CURRENT/同协议、旧进程真退且显式发起，不自动重试；未提交尾更新范围0…2048、额外VAL范围0…1pass作为未知attempt成本，不能当0或精确计数。所有实际Popen.wait终态和异常身份均保留。没有删除旧资料、下新数据或开旧test/外部。

已保留两次准备失败：input_v01的恢复拒绝分支缩进错误在parse前退出，0数组/NN/更新；input_v02的纯合成测试先load Adam后构造scheduler误读动态WD为baseWD，原restore正确拒绝。input_v03只将测试构造次序改为正式路径的先建scheduler、再load Adam/restore scheduler，以及新准备/合成回执标签。正式训练算子与原门不改；原件及真EXIT1保留。必要纯合成仍0真实NN/optimizer，不冒称真实训练工程。

完成标准：三个完整fit+真实退出、完整预算/选点和身份绑定、独立保存/缓存有限审计、中文图文报告与提交归档。阴性同样完整交付，goal保持ACTIVE。独立审阅/具体执行放行由协调端写绑定回执，收到即唯一原launch，不追加人类许可。

## 最后driver恢复保护订正（正式未启动）

协调已审定的两项纯运行保护在input_v04/PROTOCOL_V02实现：progress及STARTED必须匹配当前active的PID/UID/ticks，第三fit准入要求本attempt新完成至少100更新；恢复跳过COMPLETED必须有与其process一致的true_Popen_wait EXIT0。8个纯metadata正/反例实际通过，0数组/NN/optimizer。原input_v03/46c40fba协议保留；train与synthetic数学字节完全不变，复用SYNTHETIC_V02真EXIT0，不重跑整套pure或旧工程。当前正式冻结协议为7e82aff665e70ab5c83f7ee450652235e76079fea5b08f9fc1290132acbe0ccb，唯一正式入口input_v04。

## 历史启动事实：D43 ACTIVE（当前已完成，见末段）

2026-12-03 10:54（Asia/Shanghai）已按input_v04唯一launch进入正式三fit；监督3571817/UID1012/ticks153863149。三worker分别3571822/3571823/3572028，实际自身身份/CPU/GPU与原登记一致，完整475record缓存均7,080,364,460B，原752块−1桥每seed r/MSE最大差均0。第三在前两项本attempt400/300新更新和资源满足后自动准入，未用成绩。一次真实快照3900/3800/2400更新；CUDA reserved各7,721,713,664B、RSS约1.64GB，CURRENT实物约7.244MB，root/fit无正式FAILURE。详见LAUNCH_OBSERVATION_V01.json及ADMISSION_THREE_000.json。

训练未完成、无最终科学结论，goal仍ACTIVE。保持冻结协议/源/预算，按异常、阶段或完整结果报告，不因中途VAL改动、不重复启动或额外pilot。完成后独立保存/缓存核验由协调按结果前冻结范围执行；本地只回传白名单轻量材料。

## 当前终态：三fit完整完成

三个原attempt000均真实Popen.wait EXIT0，root COMPL/EXIT与supervisor终态0已核；每seed5完整轮/2,508,400更新，合计7,525,200更新/15轮，全部selected−1、SHA同initial。末轮均r .152364508955低于起点.162819584952，未产生新候选。无正式失败、恢复或额外pilot；原协议/源不改。预冻独立审计实际PASS（51,338检查/全部selected与末轮评分/限定六段NN，非全EEG重放），完整REPORT/REVIEW/四图及81项轻量结果已落，图文终验和归档继续，研究goal仍ACTIVE。
