# D47 唯一决定：冻结七系统在原48人seen记录的跨记录评价

2026-12-04。D46完整独立数值、全文和四图已通过，三种预定组合在旧开发VAL总体改善。依据用户持续goal与既有合法资产授权，现准许执行本轮固定评价，不需要再向用户申请同范围许可。先收束D46提交/完整归档，然后直接实现、必要纯合成、一次具体源/协议核对及结果前独立审计冻结后执行；不止交metadata，不加真实工程pilot。

## 科学问题与唯一矩阵

检验已在D46固定的输出组合是否在另一条同人记录保留优势。唯一七规则保持T3、W3、E3、C6=(T3+W3)/2、ET6=(E3+T3)/2、EW6=(E3+W3)/2、ETW9=(E3+T3+W3)/3。ET6对C6为六成员替换主对照，ETW9对C6为增加E3主对照；仍完整报告D46全部14配对（三新规则各对四控制，加ETW9对ET6/EW6），不按新seen结果选权重、seed、checkpoint、人员或故事。没有额外规则、K6、可学门控、统计显著性网格、LOFO或bootstrap。

这批test_seen曾在多轮旧实验评分，不能称新的盲测或外部独立复现；本次是POST-HOC INTERNAL EXPLORATORY跨记录证据。同人个人模型，26人对应family在个人TRAIN出现，不能冒称未见人或全未见来源。保持原48人；sub-001无匹配record，不能补别的记录或训练人。阳性不自动达到SOTA/ICML创新，阴性不追加比例或epoch。

## 唯一输入与算子

- 只用原D40协议 `38446980cf8bd25f53087671d1b2ddef4d0681050fe973cb79775c097b136a49` 的48条记录/96个waves+valid缓存，共137063487B；目标只来自原七列物理缓存第七列。先T3/W3/C6全部1788旧块按原1e-12门桥接，并持久写成功凭据，才可加载E权重或执行新E前向。
- E为D45原 `606b72197c99d1b38b322948a5cc6dfd358d982ac154fc48de00f7bb2aaf4e0d` 的同48人×seed1024/2026/31415共144个selected，模型保持原L_E628131参数。固定原D44 EEG规范、env mean/std和三个原TRAIN正仿射a,b；没有重新拟合或目标可见适配。
- 仅新增读取这48条既有processed EEG。薄loader保持D44实际先commonN裁剪、FP32转换和旧channel归一化；原二维通道方向明确核查。不得调用会打开音频/Mel/原target的全Signals loader。原独立目标文件、其他21条seen、旧heldout、ds004408、TRAIN/CAL/VAL原数组全部关闭。
- 原30秒1920点、从0起不重叠完整瓦片，record内B8，真实尾输入[N−1920,N)只填尚未覆盖后缀；与D44/D45部署相同，无预测Hann混合、无padding伪尾/跨record。原正Hann mask只用于评分，不改变预测。
- eval/no_grad、FP32、TF32/AMP关闭，与原模型路径一致；输出fused先逆原target统计，再施加对应seed既定a,b一次，再三seed物理波形平均为E3。其他两head可随原模型共同产生，不新增性能规则/选择。T/W均0新增NN；其现成物理缓存不再次标定。

## 精确预算、保存和边界

沿[已核元数据](COORDINATOR_SEEN_E_GEOMETRY.json)，不需要重算上游审计：48人48record/common2404407点，596原3840块/2288592评分点，五story22/4/7/6/9人。E144model-record、3825个1920输入窗（含144个真实尾）、561次record B8调用、7344000输入sample-times；0optimizer/fit/校准/新统计。

七规则4172块/336人/35story；14配对672人/70story。评分保持块r/MSE→人内均→48人等权宏，按原group记录故事汇总，不改变支持。保留所有正负例、身份/计数/各组件时间、真实Popen.wait EXIT与全部完整表。E3只另存48条完整FP64预测一个NPZ（payload19235256B，header另实计）及权重/record/规范绑定manifest，足供独立复算；不重复保存七套全波形或T/W旧数组，不回传任何权重/规范/预测到Windows。

新根建议 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_seen_complement_20261204`，本地 `reports/pub_01/s03/incremental_continuity/long_window_seen_complement/run01`。一worker四CPU，GPU4GiB/RSS4GiB、wall1200s、根256MiB、SATA至少64GiB。此为保护上限，不是ETA。资源若实际超界，保留原件报具体原因，不擅自重跑/放宽。

## 实现与审计

只做薄接口相关mock：48人/旧cache列与record映射、原raw方向/裁剪/FP32规范顺序、1920/非整倍尾与B8拼接、固定物理尺度一次、七公式/十四配对、异人宏/非finite拒绝。已有数学测试复用，不新做真实数据pilot、NN工程或训练。

准备时144个E selected和规范/尺度按旧可信回执实际SHA一次核验后stamp复用；96个D40缓存按可信原manifest各一次核验；48EEG按既有可信身份/stamp绑定，任何缺失身份先报告，不用新目标成绩补证。绑定实际导入源、原D40评分表与D45/D44依赖，SOURCE集合稳定；父子UID/PID/startticks及CPU/GPU自身准入，真实exit。

协调在结果前冻结独立审计：全E3/旧T/W缓存独立直接公式重评分全部规则/配对/故事，独立确认144权重/统计尺度来源与真实预算；另仅预定sub-002首B8、每seed一次共3次B8（最多24输入窗）的有限E前向，核E3首15360点，原finite/精度门事先固定。0新fit或标定，不重做D30/D40/D45全量NN审计。工程与完整run、有限独立点检成本分账。

源码/冻结/必要pure一次实际核对通过即正式唯一launch。完整结果交审后精确commit/push当前分支，保持D46与此前报告/归档不变。患者/STN、下载、新架构、新数据、服务器Git、原CNN/TRF/stash、自动PR合并均禁止。goal ACTIVE。
