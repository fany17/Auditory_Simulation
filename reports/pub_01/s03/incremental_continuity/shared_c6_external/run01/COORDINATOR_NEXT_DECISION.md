# D42：同一共享六专家的既有留出人员固定评价

2026-12-03，科学矩阵与实现已审定。沿用户持续goal和既有公开资产授权执行，不需要人类重复许可。D41完整报告/归档收束后接续；D41已完成结果不改，也不根据其外部分数调权重。

## 问题与结论边界

检验D41完全相同的共享T/W/C6在原训练人员之外的既有Sparr test_heldout记录上是否仍有相关性优势。13人相对原TRAIN/VAL人员不交叉，但其75条记录早已评分；标为POST-HOC INTERNAL EXPLORATORY，不称新盲测、独立确认、个人C6迁移或SOTA。来源family可能有训练暴露，不将“未见人”写成“未见故事”。普通六专家平均没有新方法创新，也不与单专家作等算力声明。

## 唯一冻结矩阵

- 原SPARR_TEST_MASK的完整75条/13人/9目标文件，1172合格3840块、4500405有效点、4630357共同样本。保留完整phase原顺序、offset、48119 native窗和所有原排除/评分支持，不重新选人/片段。几何由COORDINATOR_HELDOUT_GEOMETRY.json绑定。
- T为D41同三seed1024/2026/31415完整FT epoch4+原固定正仿射/Ccap，直接复用D10 seed*/test_heldout_latent.npy及test_heldout_P.npy。每seed Z/P原schema是48119×8×192/48119×192 FP32；当前六文件997796352B。原D10三checkpoint路径/SHA及norm+九读出资产pins已独立JSON核对全等。禁止pre-FT final_latent、外部45429窗或个人模型替换。
- 固定物理FP64重建144357 native窗，沿原读出/首4窗fallback/192窗96hop Hann。三T全部3516块r/MSE与旧D10 Ccap逐块原绝对1e-12门通过后，才构造/执行任何新W前向。T新增encoder/head NN为0。异常则保留真实失败并定位，不跳桥/改阈值/换模型或自动重跑。
- W与D41同三D27 initial SELECTED epoch76/76/103，原Small 150433参数/eval/CORE4096/halo124/原TRAIN channel norm。一次225 model-record、3498calls、14702775输入sample-times。使用原Sparr64通道输入，不套外部128→64模板或全record gain。
- 固定12规则：六T/W单专家、三同seed C=.5(T+W)、T3、W3、C6。0新fit/校准/权重或lag搜索。C6是一个六专家系统，不能拆成三独立重复。
- 原有效点块r/MSE→人内全部块均值→13人等权；不改变为人内等record或全点pool。保留全部14064块、156个人规则行、12宏、65人配对/5摘要，原三C分数均值只作标记参照。9个目标组条件表先人内再人宏并列实际参与人数，不视为独立n，不追加bootstrap/p值或LOFO搜索。

## 资产与范围

D10协议SHA14b2cedd0df026637624afbc63004c3803644d420e7966bad234cab33babb78e。旧SPARR mask/manifest原SHA固定；75 EEG/9目标的当前stat须与D10原输入stamp逐一一致（协调已独立检查全部150 record-view字段匹配），不新采stat后误称已证明历史身份。

旧D10缓存没有历史Z/P gold SHA：明确这一事实。prepare对六现有缓存各一次实际hash并冻结当前SHA/stamp，保留原完成、RAW_FT/CACHE_BRIDGE及独立历史audit来源；不能把新SHA说成历史gold。仍需完整3516块旧Ccap桥。实际源、模型/统计/旧引用与相关JSON全部绑定；既有W、T共享权重和规范化哈希复用已核身份，不再次无谓读大payload。没有新下载/患者/外部或seen数组开放，不跑原test全入口带入其他phase。

## 执行预算与证据

仅server2203，新独立根建议/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_shared_c6_heldout_20261203；Windows shared_c6_heldout/run01只代码/轻量结果。单worker4CPU/单闲置GPU、RSS8GiB/CUDA4GiB、wall1200秒、根512MiB/SATA保留64GiB。七列[T1024,T2026,T31415,W1024,W2026,W31415,target] FP64+boolmask精确263949549B，不存12列冗余；所有波形/参数/norm留2203。以原Popen.wait和worker自身PID/UID/startticks作为真实退出/身份，无自动重试。

直接复用D41已验证的读出/评分/缓存与W逻辑，只为D10 rows/metrics schema写薄适配。必要纯合成仅覆盖新增schema/非零phase offset/首4窗及固定组聚合；不新增真实NN pilot，不重复原数学合成/原EEG工程。保存实际代码/预算后一次集中源码核对即原唯一launch。

协调预先冻结独立全部缓存/原9目标评分与原T桥、以及首记录一个固定块的独立T缓存代数和3W有限前向点检。审计不是全EEG重放，不新增训练或校准。正式及审计成本、全部单模型与多专家指标、逐人/来源组反例均报告；结果无论正负都保留。完成后全中文报告/实际图文审阅/轻量精确提交推送/完整归档。不得仅做计划或smoke后停工；也不得因固定平均的阳性就宣布研究goal完成。
