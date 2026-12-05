# D45 唯一决定：完成长窗 envelope-only 的个人适配对照

2026-12-04。依据用户持续推进性能/SOTA goal、授权2203实验及双方协调的既有授权，批准本文件唯一147fit矩阵的实现与执行。实际代码、输入绑定、必要纯合成及预算集中核对一次后直接正式训练，不再询问人类重复许可。此为协调科研选择，未承诺阳性/创新或投稿达标。D44全文和六图已实际终验，原六fit、特征和结果封存。

## 为什么只做这一项

D44共享L_E的三seed平均r为0.191921216，高于既有共享T的0.182339940和共享W的0.162819585，但尚未像强T/W一样接受个人适配。旧个人T/W分别为0.214140595/0.216585948，强C6为0.239610235。共享候选与个人强系统之间有真实的适配缺口；补齐这个缺口比重新搜索已阴性的Mel辅助更直接。先回答同一批人、同一组个人TRAIN记录上L_E能否超过个人T/W和当前强系统。普通微调本身不是创新，阳性也不能证明长连续性的独立作用。

唯一角色为 **L_E_PERSONAL**；三个原D44 L_E SELECTED（1024/2026/31415）分别给原49人初始化，147项。不加入L_EM、蒸馏、残差校正、新门、参数网格或新特征。

## 输入与模型固定

沿D29 `INPUTS.json` 的49人、每人原TRAIN列表，共305记录；其SHA `f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c`。每人仅自己的原TRAIN，原VAL每人一条，共49记录/752块/2,887,631评分点。不从VAL择人、换故事或剔除不利记录。原每人record顺序和ID精确映射，禁止按列表位置误配模型/缓存。

复用D44冻结L_E模型（628131参数）及原1920点/30秒输入、TRAIN hop960、B8。模型、PCC公式、三头权重 fused+.1local+.1context、FP32/TF32off/AMPoff和原true-tail部署不改。所有参数参与微调。旧64Hz EEG及D44 target norm原样保留，不重新拟合个人规范，不读取Mel数组/原音频，不提新特征。

三份D44 SELECTED权重、原selected预测缓存、EEG norm/target norm和三份TRAIN AFFINE全部逐项绑定；已有可信SHA在准入核一次、随后仅未变stamp复用。不覆盖D44。原正仿射a,b在个人训练前冻结，后续对该seed个人fused输出固定应用；**0新增全局/个人/VAL标定**。raw和固定尺度MSE同时保留。固定旧尺度可能不适合个人输出，应如实报告，不能事后再拟a,b改善MSE。

## 唯一优化与停止规则

每项全新AdamW：lr **3e-5**、wd.01、betas(.9,.999)、eps1e-8，全局梯度clip5，非finite直接失败。lr取共享训练初值的十分之一是本轮预定适配选择，并非从多个lr筛出最优；无额外lr试跑。ReduceLROnPlateau保持D44 max/factor.5/patience2/threshold0 absolute/cooldown0/min_lr1e-7/eps1e-8，在baseline r调用一次初始化best，随后每完成一轮按本人的VAL块均r调用。

最多21完整epoch（0…20），连续5完整轮无严格提升提前结束；合法候选包含原共享起点 **−1**。baseline来自D44已核缓存，用同一评分函数在原目标/mask全桥，三个seed合计752×3块；不得另外做整轮共享NN起点评估。选最早严格最大个人r，精确tie保留更早（包括−1）；−1不计训练epoch或新优化。停止判断后不推进未执行epoch游标；记录selected和last及完整轨迹。因−1保护，selected相对原共享不下降具有选择规则保障，不能据此单独声称无偏泛化增益。

窗口保持原record内无跨界。每个人/epoch的完整无放回排列采用NumPy SeedSequence([seed,45,整数subject_id,epoch])，训练随机流另用同四元组的稳定派生值，禁止依赖Python hash/队列时序。验证eval/no_grad且不消耗训练dropout随机流；保存实际排列SHA。相同个人记录不等于与旧512/hop6网络相同监督呈现/optimizer预算，须明确区分。

## 精确预算及存储

[独立纯JSON几何](COORDINATOR_PERSONAL_GEOMETRY.json)绑定原输入：305记录/49人，一个全人员epoch为17,505窗/2,221个个人B8更新（每人31–58步，尾批各自保留）；3seed×21轮上限 **139,923更新 / 1,102,815窗 / 2,117,404,800目标点呈现**。真实pat5成本另列，不用上限冒充实际执行。

每完整全人员VAL轮1560个1920输入窗、212个record内B8调用；最多63轮合计 **98,280窗 / 13,356调用 / 188,697,600输入点**。−1只复用原缓存，最终selected/last和固定集成复用同次验证缓存，0重复专家NN。每人只载自己的TRAIN+VAL，不载全426/49 GPU缓存。

保留每fit原子CURRENT（网络、Adam、scheduler、RNG、真实终态游标/计数）、SELECTED及FINAL网络、selected/last三包络分支FP64物理预测、完整逐epoch标量/退出。selected/final三seed三分支载荷422,646,480B；两best两last轮换bank载荷上限845,292,960B，另计header/权重/原子临时文件。CURRENT引用的旧bank在新CURRENT原子提交前不可覆盖；原子保存fsync/replace，所有部署系数/模型/预测服务器only。

fresh-start-only，不承诺新布局续训等价；故障保留原证据并报协调，禁止静默重试/重置。纯合成核个人索引/无替样、真尾及跨record、−1/tie/pat5/终态、baseline缓存映射、原子bank引用与身份即可；D44已实际验证同模型B8/B6/目标/部署，**不再新增真实工程更新或VAL性能pilot**。如出现新真实工程需求先说明具体未覆盖风险，非重复人类许可。

## 评价与性能门

全量逐seed、逐人、五story报告initial/selected/last的fused r、raw及固定尺度MSE；local/context仅同模型描述，仍非独立短窗/连续性消融。固定附加输出只有一个 **PERSONAL_E3**：所有三seed selected固定尺度物理预测等权平均，0新fit/搜索。不新增E与C6混合。

逐seed与原共享E、原个人T/W配对，PERSONAL_E3与共享E3及最强C6比较，旧T/W/C/C6仅复用原发布表/已存预测所需评分，不重复训练。性能优先门是超过个人T/W，单一系统须进一步超过强C6；报告每seed和人/story反例，不能仅报−1保障下的共享增益。若未超过则封存该具体矩阵，不按VAL加epoch/lr/Mel或挑成员。三专家与六专家、30秒未来权限与旧短窗、继承共享E训练成本和新个人成本分账，不宣称等算力或独立SOTA。

旧VAL反复开发且本轮按个人选点，全部是POST-HOC INTERNAL EXPLORATORY。旧test_seen/test_heldout/ds004408继续关闭；阳性也须后续独立决定泛化证据。无新患者/下载/服务器Git/自动PR合并；goal ACTIVE。

## 执行与独立验收

新服务器根建议 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_long_window_20261204`；本地轻量 `reports/pub_01/s03/incremental_continuity/personal_long_window/run01`，自有 `scripts/pub_01_s03_ss07_personal_long_window*`。不修改D44 frozen runtime；必要薄适配新入口引用明确SHA。

每worker4CPU/RSS4GiB/CUDA4GiB，最多8并发/每卡4，2→4→8只按当前PID身份、本人完整cache、实际至少一整B8优化、实际资源准入（不是性能）。D44全缓存GPU7.08GB不适用于个人加载；新峰只能以原正式首步实际观测为准，资源不满足不加并发。每GPU保留至少4GiB物理余量、SATA至少64GiB、新root8GiB；单fit6h/queue48h仅保护非ETA。准备forecast必须包括全部原子临时峰；超界先报告实际容量，不能永久删除旧资料。

正式结果前协调固定审计：147项输入/selected−1字节来源/全轨迹选点/Adam计数/终态/真退出/缓存与权重绑定；全部selected+last保存三分支及raw/固定尺度/一个PERSONAL_E3独立重评分；预定sub-001每seed selected+last各一次B8部署首窗（共≤6调用/48窗，若同权重可去重），0训练/重新标定。有限NN不是全部原EEG或独立架构推导。实际运行源和必要纯合成集中核对通过后执行者立即唯一launch，协调负责最终独立审计，执行者负责完整中文图文、原始轻量全表与归档。
