# D49 唯一执行决定：固定九专家的单模型知识转移

2026-12-04。沿用户 ACTIVE 性能/SOTA goal 和既有2203实验/双方协调授权，批准本文件唯一 G/D 两角色×三seed矩阵的实现、必要纯合成、一次教师准备和六项正式训练。实际源、输入/预算绑定及结果前独立审计计划集中核对一次后直接执行，不重复询问用户。普通知识蒸馏不是创新声明，阳性、可压缩性和发表潜力均待数据检验。

D48数值、完整图文和归档已闭合，原结果不改。已实际读 metadata 源及真实 EXIT0/JSON（SHA646e146bc5227f8b54f3b535c5820b1c21b77a571bb019173314c2c06279d259），并与[独立几何](COORDINATOR_D49_GEOMETRY.json)核对。原426 TRAIN与T phase记录集合/人员/N/EEG/target路径完全一致但顺序不同；新实现必须按record键映射原offset。

## 一次固定教师准备

teacher始终 q=(T3+W3+E3)/3，使用D48已绑定的共享T/W/E权重及原物理尺度，不能根据外部EW6结果换teacher。只有原426 TRAIN可生成蒸馏监督，原49 VAL只作验证/固定参考，旧test_seen/test_heldout/ds004408继续关闭。

T复用D8同FT的三份train_latent/P，原D16输入已登记历史SHA；prepare按可信SHA各核一次，随后stamp复用。原phase252454窗，先按record找原offset再用原Ccap/统计/正仿射及FP64 Hann；前4 native窗保留原calibrated-P fallback。0新T NN/读出拟合。E复用D44三份SELECTED_TRAIN_FUSED.npy（每份24297126 FP64点、原学生record顺序）及旧manifest；这些已逆target norm但未affine，每seed应用原AFFINE恰好一次。0新E NN/目标规范/尺度拟合。

W没有登记的同权重TRAIN预测容器，本轮只新增一次原共享W连续推理：1278 model-record、18528 CORE4096/halo124调用、77165193输入sample-times。raw方向/common crop→FP32→旧TRAIN EEG norm顺序沿D27/D42，不用外部gain。eval/no_grad，原W FP32/TF32 matmul=false、cuDNN=true及来源固定；与学生TF32关闭设置分开，不能把学生flags误套教师。不存在新TRAIN性能pilot。所有原缓存、规范、系数/权重及代码按实际来源绑定，不能仅凭存在/stat声称当前SHA已核。

按record流式累加，禁止完整三seed T/W中间波形落盘。最终仅一份TRAIN q FP64（24297126点）和bool合法mask，header各128B，manifest含record段、全部来源SHA/oldphase offset/统计和三类计数。共同合法支持为原正Hann [1, ((N−192)//96)*96+191)，全record共24275628点。其余点填固定有限占位0、mask=false，**从损失和教师统计中完全排除**，不得补成训练标签。禁止对NaN先乘0再求和；masked loss先取合法元素，纯合成核无效点不影响数值或梯度。

teacher T/W可能使用学生crop之外的小halo，E固定全局1920瓦片与学生hop960半移窗也不总同锚点，软标签可依赖当前学生crop外EEG。这是额外离线监督的信息权限，不保证学生能逐点精确复现；不为此修改原窗口、mask或teacher，不能据结果证明因果连续机制。

教师在这些TRAIN数据上已有拟合，非OOF；旧VAL选过教师checkpoint。这是监督蒸馏的继承成本和选择限制，不当作独立泛化或无偏残差校准证据。

## 原缓存参考及桥接

原49 VAL仅使用已存同权重T val latent/P、D43 SELECTED=−1的共享W物理缓存、D44共享E selected三头物理缓存/旧affine。D43 metadata已核selected_sha=initial_sha=D48 W SHA。不得拿D43末轮、D45个人权重或旧测试缓存替代。

同一prepare阶段先完整桥接原T/W/E各三seed×752块（E按原selected校准fused尺度），再桥原D44 E3固定均值752块，共7520个既有块r/MSE参考，沿abs1e−12门；没有T/W/E额外VAL NN。新参考只固定T3/W3/E3/C6=(T3+W3)/2/ETW9五系统，原同49人/752块评分，不拟合或择优。缓存只用于这些既定参考和独立审计，不作学生训练标签。参考计算不保存新的完整VAL波形，现有源缓存可由独立审核复算。若真实旧reference schema导致计数不同，在任何新W前向前据实际证据报告，不伪造gold或重复推理。

## 学生与唯一目标

G/D每角色seed1024/2026/31415各一次，从原D44 `model.make(L_E, seed)`随机初始化，共628131参数；不从teacher selected微调。沿原30秒1920点、hop960、全426 TRAIN，原EEG/target norm、三头/结构/dropout/FP32/TF32off/AMPoff、SeedSequence([seed,44,epoch])完整无放回排列及模型随机流。

原三头PCC损失 L_P=fused+.1local+.1context 保持原mean-var+1e−8。仅fused新增mask有效点总体MSE；每批先合计合法点再平均，不按record/窗重新加权。fused、y、q都用原D44 TRAIN envelope mean/std坐标，q先用FP64旧物理值和固定norm转换再FP32；G/D共同mask完全相同。

- G：L_P + 0.1 MSE(fused, y)。
- D：L_P + 0.1 [0.5 MSE(fused, y) + 0.5 MSE(fused, q)]。

0.1/0.5为本轮固定选择，非搜索最优或梯度等范数。G分离新增幅值监督与teacher知识作用，原D44 PCC-only三seed在同结构、初始值、顺序、预算及选点条件下直接复用，不重训。保留每轮PCC/真实MSE/teacherMSE及valid count，在线变权轨迹不冒称静态完整epoch重评分。G不需要访问q数值，只需同一固定mask。

新AdamW lr3e−4/wd.01/betas(.9,.999)/eps1e−8、clip5；ReduceLROnPlateau原max/factor.5/patience2/threshold0abs/minlr1e−7/eps1e−8，逐完整VAL后调用。各固定60轮，无patience提前停；每轮全49人宏r验证，最早严格最大fused r选点，精确tie保留更早。只候选epoch0…59，无随机起点−1。不按VAL延长预算或变比例。

每轮24686窗/3086更新、尾B6。六fit上限暨规定预算1110960更新；原PCC目标呈现17062963200，新增辅助有效呈现17062799040；有效并集24107064（原窗口并集24107520），456个重复呈现差来自原Hann端点，G/D同支持。模型全量参与训练，fresh-start-only，故障原证据保留，不静默重启或恢复。

## 部署、校准与比较

VAL沿原无重叠30秒瓦片加真实末输入只补后缀、不做预测Hann混合，原752块/2887631有效点和49人宏平均完全不变。每fit60轮共360pass/76320B8/561600窗/1078272000输入点，selected/last复用同次三头cache，不再NN重评分。

六selected各一次原426 TRAIN完整true-tail部署，按原所有commonN拟全局正仿射到真实y，2556 model-record/10662B8/77370窗/148550400输入点；六次OLS额外成本单列。原norm不重拟，无person/story/VAL尺度。斜率非正/退化/非finite明确CALIBRATION_FAILED，不筛记录或换标定；r及raw MSE照实保留。保存同次FP64 TRAIN fused预测及原充分统计，支持独立OLS审计，不增加前向。末轮不另拟尺度。

完整报告selected/last的三头raw r/MSE及selected校准fused，六fit全轨迹/人/story。固定两个新增系统仅G3、D3：各组三seed selected校准物理均值；0weight search。主比较逐seed D−G、各角色−原同seed PCC-only E；对原共享T/W逐seed及三seed均值保留。G3/D3分别对固定T3/W3/E3/C6/ETW9，并保留D3−G3和所有人/story反例。不得把shared和personal模型跨适配混排。

D仅胜PCC-only而不胜G，不能归因蒸馏；只r改善不能称双指标改善；D3不及teacher可报告压缩代价，不能换teacher或事后调λ。既有VAL反复用于开发，全部POST-HOC INTERNAL EXPLORATORY；不开旧外部/测试“补阳性”。普通蒸馏/均值不是创新，连续性机制和SOTA证据仍未完成。

## 实际资源与持久证据

当前metadata自由SATA72607457280B，保留64GiB后3887980544B。现完整forecast3576180754B，约312MB余量，**4GiB根上限不等于已全部预留**。准入重新核64GiB+完整forecast，运行持续核64GiB free及4GiB本轮root；旧资产不复制、不删移。所有实际writer上限纳入manifest，不能额外落全T/W中间数组或重复TRAINcache。若无法满足准入，保留事实报协调处理存储，不能临时改变科学矩阵或永久删除资料。

最多2并发、每卡1worker/各4CPU、每worker12GiB CUDA reserved/8GiB RSS；沿D44已有475cache载荷7080364460B，D新增teacher+mask最多121485630B，G只有mask24297126B。旧L_E实测reserved8623489024B仅作依据，新增峰实测报告；每GPU至少4GiB余量/host至少64GiB。teacher阶段单worker4CPU/同限、7200s；fit24h/queue96h是保护界非ETA。旧E实测两倍20466.791worker秒只是六fit投影，不含新增W教师开销。

原子CURRENT含网络/Adam/scheduler/RNG/真实游标、selected/final网络、两best两last三头banks/manifest引用与真实退出沿D44保留；每CURRENT16MiB、model3MiB、原bank几何、双worker临时峰及128MiB全部轻量余量按metadata计。每个固定G3/D3只存一份fused输出。数组、部署系数、权重仅2203，Windows轻量结果；每进程自身PREIMPORT/STARTED/PID/UID/startticks和true Popen.wait完整。

## 必要检查和执行边界

复用已通过D44模型/部署工程，不新增真实工程更新或性能pilot。仅新增算子的纯合成：异序record/offset接合、Ccap前4与Hann/真尾支持、E未affine→一次affine/错误双应用拒绝、mean3三类等权、mask有效点MSE手算与梯度（含B6/无效占位/常量）、G/D同初值/原随机流与排列不变、原子bank/预算计数。不要重复整套旧模型工程。

实际四/多入口源码冻结、输入一次SHA和已变stamp拒绝、上述pure及完整预算核过后，写同时绑定协议/教师准备链的执行审阅，立即一次teacher准备→原六fit队列。结果前冻结独立审计范围：全保存评分/选择/成本/源与teacher mask、六selected TRAIN OLS；teacher q仅预定有限原W core点检配合已存T/E重构，学生仅预定有限B8点检，不冒称全教师或全学生EEG重放。具体schema/source到齐后一次定界，不追加实际性能门或用户许可。

原患者/新下载/服务器Git/原CNN/TRF/stash/自动PR合并边界保持。目标 ACTIVE，性能、泛化、连续机制和创新证据必须由后续真实结果证明。
