# D36 强T/W/C共有残差的时间尺度诊断

完成补充（2026-12-03）：原全部谱计算已完成、原收尾double-close导致真实EXIT1，原件保留。独立只读finalizer真实EXIT0，有限独立audit_v02真实EXIT0，0重算原cache/FFT/NN；三种状态与范围见[REPORT](REPORT.md)和[REVIEW](REVIEW.md)。HELD C残差/target功率比0.960476562、IS0.883400442，高共有残差不等于可学EEG信息，无新性能/SOTA。下文为执行前预定规则历史，不覆盖实际失败与后置收尾事实。下一步仅[probe元数据可行性](NEXT_SCOPE.md)，未新fit。

2026-12-03 · PUB-01-S03_SS07。唯一[协调决定](../../personal_hq_control/run01/COORDINATOR_NEXT_DECISION.md)已授权实现、纯合成/元数据和实际源一次审阅后的正式缓存诊断。本稿落盘时准备完成、真实CAL数组尚未读取。D35完整图文/归档已收束，goal仍ACTIVE，当前不授权新fit/专家NN。

## 固定输入和支持

只读D33 fold0的原85 CAL、全49人、三seed1024/2026/31415，来源HELD helper T/W及同记录full专家IS T/W，固定C=(T+W)/2，共18来源×seed×方法组合。不读VAL/test/外部数组、不加载checkpoint或新增EEG/音频，不下载/复制新cache、不拟合尺度或频段权重。helper的直接权重与统计排除CAL family，但既往架构/预算开发暴露和helper/full不同预算仍存在，不称全流程盲法/完整cross-fitting。

从每个原共同bool mask连续区间的首有效点起，切不重叠完整3840段，64Hz，不跨record、不填零或压缩无效点。metadata与协调独立JSON几何一致：common4,595,952点、Hann有效4,591,702点；1153段/4,427,520点，未入段余数164,182；49人均有13–37段。实际覆盖4个family：audiobook_1 660段、audiobook_2 299、audiobook_10 40、audiobook_12 154。不把原held名单上的其他family写作实际覆盖。两来源×3seed共6918段实例，七带宽表48,426行。

HELD float64[N,7]列固定T1024/T2026/T31415/W1024/W2026/W31415/target；IS float64[N,4]列固定T/W/target/既有EEG功率，最后功率列不用于本诊断。只绑定和读取680个已有CAL wave/mask文件；正式首次读时验证各自旧SHA，340个实际mask每个只读/核验一次，并核两来源目标完全一致。来源JSON含checkpoint路径/SHA但不加载或复核上游神经训练。

## 谱与偏差定义

物理target、T/W/C分别去段均值，再乘固定对称Hann `0.5−0.5cos(2πn/(N−1))`。FP64 rFFT；每bin能量 `fold*|F|²/(N*sum(w²))`，内部fold2、DC/Nyquist1。全bin和对应窗平方加权的中心化能量，不是无窗原MSE。去均值后的Hann仍可能产生DC，该bin归第一带。

七带为[0,.5)、[.5,1)、[1,2)、[2,4)、[4,8)、[8,16)、[16,32]Hz，末带含Nyquist。保存target与T/W/C预测功率、三残差功率及T/W实交叉能量。验证每段Parseval、`PC=.25(PT+PW+2X)`以及无窗MSE=中心方差+偏差²。偏差均值、**每段偏差平方的平均**和无窗MSE独立保存，不误写为汇总偏差均值的平方。

所有相应层级先汇自能量/交叉，再算残差÷target功率、`X/sqrt(PT*PW)`的有符号谱相关。后者标签明确不是经典MSC，不计算单FFT bin的必然单位相干；分母0记NA并计数，不用自适应epsilon。主表先人内等段能量，再49人等权；3seed分开，等seed描述亦先平均能量再取比，不平均各人的比值。

逐record、逐人、family完整保留。family条件均值仅对有该family的人等权，列人数；另给固定49人分母的family能量贡献，四family贡献和严格复原主宏能量。逐family留出重算各人的剩余段均值，对无剩余段的人标缺并列名单/分母，不假称仍是同49人支持，不据此删数据或挑阳性。

FP64恒等门在首次真实缓存读取前固定：`abs(diff) <= 2e−12 + 2e−11*max(abs(a),abs(b))`；绝对项处理零功率，relative项保持物理尺度。首次合成实际238检查全部通过，maxabs2.22e−16；含3Hz非边界已知正弦、单独边界索引、真正Nyquist±1、正反残差、零target/残差、常量偏差/DC、mask断点/尾、人员等权与先汇能量后比。合成0真实缓存/NN/更新；源和原回执保留，不做神经工程。

## 预算、冻结和交付

独立根 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_spectrum_20261203`，旧输入只读。input_v01三显式源，PROTOCOL_V01 SHA `c42e0a4c65da0664493e79707e7c46d5b7a3425b38cacbb936e6a7056d49478d`，FROZEN绑定源/来源与680cache身份。无GPU、单4CPU、RSS2GiB、wall300秒、持久根32MiB；逐record流式，不保存FFT数组。强制CSV行长上界和所有表/metadata余量预算32,104,064 B，低于33,554,432 B；同时监控实际RSS、wall和根大小。

实际执行需绑定本协议的EXECUTION_REVIEW通过后唯一launch，父持有Popen并真实wait，PREIMPORT先绑定CPU和空CUDA再导入NumPy。全计数、输入字节与实际输出/资源/NA入账；失败保留，不按结果追分重试。所有数组仅2203，本地只镜像协议/标量表/静态图和回执。

本轮只描述固定混合消去和共有误差的尺度，不决定最显著频段或新路由。不以残差存在证明可由EEG学习，不把低频target本来更强当表示缺陷，不以IS或单family现象批准新模型。正式表和有限中文图文完成后，协调独立复算关键谱与汇总，再决定是否存在值得研究的核心时间表示问题；新fit/NN必须另有明确矩阵。
