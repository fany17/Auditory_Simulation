# 固定ETW9 → 单L_E：唯一接口事实与六fit预算

2026-12-04，仅执行既有JSON/源码/文件stat核算，0数组/权重/系数解码、0NN/fit/新评分。原D48封存包不重建，本文件是其后授权的metadata，不冒称已包含在8f4ccfa8快照。机器事实：[FEASIBILITY_V01](KNOWLEDGE_TRANSFER_FEASIBILITY_V01.json)；实际3693398/UID1012/t160581211、truePopen.EXIT0/.073048秒；源码`pub_01_s03_ss07_knowledge_transfer_metadata.py`与服务器执行原件逐SHA一致。

**结论：原426 TRAIN/49 VAL接口可实施；T和E TRAIN输出可复用，W需要一次新TRAIN推理。当前仅元数据结论，不是已生成teacher或已启动六学生。** teacher仍固定(T3+W3+E3)/3，不因外部EW6更高而换teacher。新学生从原随机初始化开始，不从teacher的selected权重开始。

| 来源 | 已实核的身份/支持 | 新增科学计算需求 |
| --- | --- | --- |
| T3 | D8 `/home/fanyu/auditory_simulation_m6a/pub_01/s03_finetuned_readout_transfer_20261101/seed{seed}/train_latent.npy,train_P.npy`，各为FP32[252454,8,192]/[252454,192]；三seed共5,234,886,912B含headers，当前stat与D16旧SHA/stat回执一致。CACHE_COMPLETED.checkpoint_sha逐项等D48所用三FT epoch4：9abba8fb…/24814ea3…/68273b46…。固定Ccap λ=.01、TRAIN_TRANSFORMS/P_FT_BASELINE沿D41资产pins，不用pre-FT latent、VAL或外部phase | 0 T NN；仅流式原FP64 Ccap读出/原Hann物理重建。first4 native窗是原正仿射P fallback，不应错误套i≥4训练拟合mask丢掉这部分合法teacher |
| E3 | D44 `fits/L_E_seed{seed}/SELECTED_TRAIN_FUSED.npy`，各194,377,136B、FP64[24297126]、426段manifest；所用三个SELECTED SHA与D48一致，原selected epoch8/10/9。文件是逆target norm后的物理fused，**尚未施加affine**；三个原AFFINE各只应用一次再均值，不能把它当已标定E3再次标定 | 0 E NN；复用三文件总583,131,408B，不复制旧文件、不重新TRAIN正仿射或统计 |
| W3 | 原三个initial SELECTED SHA171623f3…/05665bb3…/86b59481…，仍D48权重。实际三initial目录没有NPY/NPZ预测容器或canonical TRAIN prediction manifest；训练源码未持久TRAIN预测。D33个人/折内或其他phase不能替代 | 新一次426 TRAIN×3=1278model-record，原CORE4096/halo124连续推理，18,528调用/77,165,193输入sample-times；0optimizer。只有这一项新增teacher NN |
| 旧VAL参考 | D43 `s03_population_finetuning_20261203/fits/seed{seed}/SELECTED_CACHE.json`三项均selected−1，selected_sha=initial_sha且等上述W，49record/原752支持同序；BEST_BANK_0每项23,492,142B。T同FT VAL latent/P及Ccap、E原selected/final物理VAL banks也已存在 | 不为参考额外重推整条VAL，不构造VAL teacher监督；学生本身每epoch原VAL评价另计 |

**record join不能省略。** T TRAIN phase的252454 native窗口顺序与D44学生/现成E TRAIN段顺序不同；已核两边426个record集合、subject/commonN/EEG和target路径逐项一致，必须按record字典join，再分别使用原T phase_offset和原E segment start/stop。不能把相同长度的flat数组按位置拼接，不能为统一teacher顺序改学生原训练窗口顺序。

## 原合法mask与规范

E和W为原commonN全长输出；T仅原192点、hop96、Hann正支持 `[1,(readout_windows−1)*96+191)`。全record共同合法24,275,628点，未定义端点/尾不得补伪标签。新teacher只存一个FP64固定均值+bool mask+来源manifest，不存重复窗口或三份完整T/W物理预测；按record流式和/累计，旧T/E tensor留原处。

沿已给[独立整数几何](COORDINATOR_D49_GEOMETRY.json)：原1920/hop960/B8每轮24,686窗/3,086更新、真实尾批6。PCC每轮47,397,120点呈现不变；G/D辅助MSE共同有效47,396,664（少456），窗口并集原24,107,520、辅助有效并集24,107,064，不能与全record合法数混淆。G的真y MSE也用同一teacher mask；L_P三头仍用原完整1920点。辅助项按batch有效点总误差/总有效点，不改逐窗等权或把missing位置当0标签。

teacher physical q先固定九专家物理均值，再用原D44 TRAIN envelope mean/std转到学生坐标，真y与学生fused也用相同坐标。原norm SHA2ed88be6…/fe09c318…，原target统计count24,107,520不重拟成teacher支持统计。T正仿射P→Ccap、W本身物理输出、E逆norm后各自旧a,b，三条路径不能重复加尺度。所有teacher资产仅TRAIN；不读取seen/heldout/ds新数组。

时间边界需披露：teacher来自原record连续/全局瓦片输出，T/W可能使用学生crop之外的±190/±124上下文；E固定全局1920瓦片与学生hop960的半移窗不总同锚点。因此teacher在TRAIN是合法额外软监督，但不保证同一30s学生crop足以精确重现它。不能以相同物理坐标声称相同信息权限或可压缩性；本候选不为此改teacher、trim新mask或扩窗口。teacher还在相同TRAIN上拟合，是in-sample而非OOF，跨VAL是否能转移仍待实际检验。

## 唯一G/D候选与旧PCC控制

仅G/D各seed1024/2026/31415，共六fit，均`model.make('L_E',seed)`原628131参数/随机初始化、原seed与CUDA dropout流、原D44 row/Grid顺序及`SeedSequence([seed,44,epoch])`无放回、60完整轮/B8/FP32/无TF32/AMP、AdamW3e−4 WD.01/clip5、原plateau与49人宏r最早严格选点（epoch0…59，无−1或pat5）。G=`L_P+.1*MSE(fused,y)`；D=`L_P+.1[.5*MSE(fused,y)+.5*MSE(fused,q)]`，系数预定，不声称梯度等范数。两角色同mask/真数据/NN更新预算，不等于含teacher生产的总费用相同。

原三个D44 L_E可复用为PCC-only控制，前提上述**实际模型/loss/初始化/顺序/RNG/精度/评估/调度**不变；旧INITIAL common hashes与源、原60轮记录已保留。新teacher加载不能重排学生Grid、改变原目标规范/输入或消耗训练RNG。若后续实现改变这些条件，必须指出控制差异；目前无需盲目重训原三E。复用不声称不同loss能沿相同权重/优化器轨迹。

六fit合1,110,960更新、360个原VAL pass/76,320调用/561,600窗/1,078,272,000输入点；辅助有效点呈现17,062,799,040。D同时有y/q两项平方误差，不能把物理点呈现数当完全相同的loss算术量。最终六selected各一次原426 TRAIN正仿射：2,556model-record/10,662调用/77,370窗/148,550,400输入点、六新学生OLS；这是学生部署尺度，不是重拟teacher。按两倍原三共享E科学wall线性参考20,466.791秒≈5.69worker-h，**不是ETA/新loss实测**，teacher W与T读出/IO、两并发排队另计。原教师训练/校准及多次开发费用不记零。

## 实际容量与唯一保存方案

现SATA自由72,607,457,280B，保64GiB后仅3,887,980,544B可新用。按原VAL三头固定shape/两last两best、原子写入与六selected/final状态计算：

| 新占用/原子峰项目 | B |
| --- | ---: |
| 单teacher FP64 NPY + bool mask（含header） | 218,674,390 |
| 六fit×四VAL banks（原每bank70,452,862B） | 1,690,868,688 |
| 六最终TRAIN标定预测NPY | 1,166,262,816 |
| 六CURRENT≤16MiB、各selected/final≤3MiB | 138,412,032 |
| 双并发VAL临时bank | 140,905,724 |
| 双CURRENT/模型临时 | 39,845,888 |
| 两个固定三学生selected fused集成 | 46,993,488 |
| scalar/source/log/header余量 | 134,217,728 |
| 合计 | **3,576,180,754** |

当前只余约312MB余裕，必须正式准入重查`free≥64GiB+forecast`，运行持续守64GiB及每个writer上限。4GiB root cap只是上限，**不是已全部预留**。不复制5.23GB T或0.58GB E旧cache，不落三份完整T/W，不把teacher/data buffer塞入CURRENT；标定NPY只写一次的原子临时计入六个最终槽，不预分配最终又额外复制。两集成只存fused，不暗存更多head/集成或中间窗口。旧资产不删除/移动。

原475记录GPU cache7,080,364,460B；D新增teacher FP32+mask≤121,485,630B，G只mask24,297,126B。旧共享E实测reserved8,623,489,024B、RSS约1.92GB，可用原2worker/每GPU1项、各4CPU/GPU12GiB/RSS8GiB作为保守候选保护界；新loss实际峰未测，不能称已证明。teacher阶段可流式/RSS8GiB/GPU4GiB、2h保护；六fit沿原24h/queue96h保护，均非耗时承诺。新增loss仅需常量/缺失mask/尾批纯合成，当前没有理由重做旧模型真实工程；最终实现/资源与科学矩阵由协调一次冻结后执行。

当前0新数组/NN/fit/评分，机器记录完整来源路径/旧SHA与当前stat；stat相同不是新payload数值或SHA审计。源/预算可接正式D49，但本文件未启动teacher或学生，未改D48报告/归档；无新方案网格、旧测试搜索、个人适配或OOF专家重训。
