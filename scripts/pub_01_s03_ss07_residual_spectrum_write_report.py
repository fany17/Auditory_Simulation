"""Render finite Chinese D36 interpretation and complete main scalar tables."""
import csv,json
from pathlib import Path
ROOT=Path('E:/BCI_LFP_EEG/Project/0_EEG_Explanation_Auditory/_worktrees/Auditory_Simulation_ss06/reports/pub_01/s03/incremental_continuity/residual_spectrum/run01')
def table(path):
    with (ROOT/path).open() as f:return list(csv.DictReader(f))
def md(rows,cols):
    out=['| '+' | '.join(a for a,b,c in cols)+' |','|'+'|'.join('---' for _ in cols)+'|']
    for r in rows:out.append('| '+' | '.join(format(float(r[k]),fmt) if fmt else str(r[k]) for label,k,fmt in cols)+' |')
    return '\n'.join(out)
def run():
    body='''# D36：强融合留下共有残差，但尚未证明其能由EEG预测

2026-12-03 · PUB-01-S03_SS07。85条CAL/49人/三seed/两来源/三方法完整完成。原科学worker完成计算后因重复关闭文件而 **EXIT1**；独立只读收尾真实EXIT0，协调有限独立审计真实EXIT0，三者明确分开。未重读缓存重做原科学计算，0新增NN/模型fit/尺度拟合；goal ACTIVE，无新解码性能或SOTA主张。

**HELD的C总残差/目标加窗中心化功率比为0.960476562，IS为0.883400442；HELD三seed为0.962758846/0.960043957/0.958626882。** C在该CAL描述指标上略低于各自T/W，但大部分目标尺度误差仍保留。残差谱相关高达约0.92–0.995，不能直接称共享神经信息或可学习残差：eT=T−y和eW=W−y含共同−y，尤其当预测带功率远小于target时，高相关可主要反映共同未预测的目标。这里没有验证合法EEG能预测这部分误差，更没有得到超过原强C/K的新模型。

## 固定对象、谱定义和支持

唯一输入为D33 fold0的85条source-held CAL、同49人、seed1024/2026/31415；HELD来自排除对应family的辅助T/W，IS来自同坐标的原full专家拟合内TRAIN输出，固定C=(T+W)/2。两者目标、mask完全一致。helper/full训练预算和适配终点不同，既往架构/预算开发也有暴露，差距不能当纯泄漏因果量或全流程盲法效果。不是完整305记录cross-fitting，也没有访问VAL/test/外部或新增原始EEG。

每record在原共同bool mask连续有效区间从首有效点起切完整3840点/60秒段，64Hz、不跨record、不补零、不压缩缺点。85条common4,595,952点、有效4,591,702点，共1153段/4,427,520点，余164,182有效点未入完整段；49人各13–37段。实际family只有audiobook_1/2/10/12，对应660/299/40/154段。两来源三seed共6918段实例、48,426段×频带宽表行，全部保留，不挑频段、种子、人员或偏移。

逐段对物理target与T/W/C各自去均值后乘固定对称Hann：w[n]=.5−.5cos(2πn/(3840−1))，双精度rFFT；每bin能量=fold×|F|²/(N×sum(w²))，内部fold2，DC/Nyquist1。七带固定[0,.5)、[.5,1)、[1,2)、[2,4)、[4,8)、[8,16)、[16,32]Hz，最后含Nyquist，每bin只入一带。去均值后的Hann仍可能产生DC，归第一带；原残差均值、每段均值平方和无窗MSE另存，不把偏差消失在去均值里。数值尺度为原预处理包络尺度的平方，不赋予额外SI声压/可听语音含义。

先在人内等段平均能量和交叉项，再49人等权，三seed完整保留；等seed描述同样先平均能量后取比。保存target/预测/残差功率和X=带内实残差交叉能量，验证PC=.25(PT+PW+2X)及Parseval。比值分母0记NA，无自适应epsilon；实际全部表NA为0。谱相关是汇总后的X/sqrt(PT PW)，**不是经典MSC，也不是单FFT bin的必然单位相干**。无窗MSE和加窗中心能量不是同一个量，更不是旧752个VAL块的主性能。

## 图1：低频差异较大，高频预测功率很小

![图1 残差相对目标带功率](results/report_v01/01_RESIDUAL_TARGET_POWER.png)

**图1。** 三panel分别T/W/C，横轴七个预定Hz频段，纵轴为先汇能量后的残差÷target加窗功率，对数轴；蓝为HELD、红为IS，深线为等seed能量描述，浅线完整显示三个seed。不同panel自动纵轴范围不同，不能靠斜率视觉排序。C的HELD七带比为0.9413/0.9082/0.9837/0.9933/0.9956/0.9988/1.0043，IS为0.7827/0.8065/0.9530/0.9844/0.9896/0.9959/1.0019。HELD与IS主要差在低频，但并非只要增高该频带输出幅度就会改进：相位、目标协方差和神经可预测性都未被这个功率比验证。

在HELD中，C预测÷target功率从0–.5Hz的0.2106、.5–1Hz的0.1761降至1–2Hz的0.0581；2–4Hz约0.0112，之后约0.0068/0.0047/0.0044。高频残差接近target、预测幅度很小，与当前输出未捕获这些目标变化相容；但小振幅不独立证明相关信息不存在，也不证明有可恢复的EEG信号，不能据此直接批准频带loss或重新标定增益。

## 图2：高残差相关不是新机制证据

![图2 有符号残差谱相关](results/report_v01/02_SIGNED_RESIDUAL_SPECTRAL_CORRELATION.png)

**图2。** 横轴仍是预定七带，纵轴−1到1的有符号谱相关，0线保留；深线为先等seed汇能量再取比，浅线是三seed。HELD从约0.919/0.940升至高频约0.991–0.995，IS也很高，两来源曲线接近。它说明T/W误差在这些输出坐标下同向程度高，不是MSC显著性或EEG共享表征。代数上cross(eT,eW)=cross(T,W)−cross(T,y)−cross(y,W)+power(y)，共同target本身可以主导高相关，尤其图1所见预测带功率很小的区域。没有独立预测性或干预结果，不能把它当连续性机制或训练新网络的充分理由。

## 图3：family贡献和支持分母

![图3 family能量贡献V02](results/figure_layout_v02/03_FAMILY_CONTRIBUTIONS_V02.png)

**图3。** 两panel为HELD/IS，每带的C误差功率由四个family固定49人分母贡献分解，四色一致、堆叠总和为1；这不是给每个family相同权重，也不是直接用660/299/40/154段比例加权。audiobook_1在各带贡献最大，约六到七成，既反映人员支持也反映原目标/误差幅度，不能直接说它的“语义类别最难”。另有family条件均值表，那里只对具该family的人等权，两种表分母不同。

预定逐family留出也保留：去audiobook_1只剩34人、去audiobook_2剩44人，去10/12均仍49人；每人重算剩余段均值，不假称同49人检验。HELD全部12个seed×留出总功率比约0.95187–0.96504，残差谱相关仍约0.94942–0.96205，没有因去掉单family变成低共同误差的景象。但支持和人员同时变化，这只是描述性敏感性，不是新留组训练或独立统计确认，不能据此选删数据。

## 图4：偏差必须与中心化误差分开

![图4 原无窗MSE与偏差V02](results/figure_layout_v02/04_RAW_MSE_AND_BIAS_V02.png)

**图4。** 两panel用同一纵轴显示物理段无窗MSE；蓝为段内中心化无窗均方误差，橙为每段残差均值平方再平均，二者之和为原MSE。HELD的C raw MSE=0.225176252，段偏差平方均值0.050759335，残差均值0.146668599；IS分别为0.180317122/0.020170564/0.081586800。橙色不是汇总残差均值的平方，亦没有重拟合a/b。该差别说明只看去均值的谱会漏掉偏差，但这仍不能单独归为纯分布泄漏或校准失败；两专家的训练来源/预算不同。

图3/4原V01超长纵轴标签有裁切，现仅用标量CSV修短标签和raw MSE共同轴生成V02，原版保留。[订正与标量摘要](results/figure_layout_v02/COMPLETED.json)明确0cache/FFT/NN/优化，未改任一数值表、正式谱定义或科学源。

## 图5：HELD/IS差异覆盖全部人员，但仍非纯因果量

![图5 人员来源差异](results/report_v01/05_PERSON_SOURCE_HETEROGENEITY.png)

**图5。** 每点是一人先平均三seed能量再计算的C总残差/target比；横轴IS、纵轴HELD，虚线相等。49/49点在虚线上方，说明当前来源差异并非只有一个人造成，点分布也保留较大异质性。这些不是49次独立family实验：只有四个audiobook family、同一人员可能有多个record，辅助与完整专家参数/数据量/选点不同，因此不能把纵横差精确当“泄漏损失”，也不能用IS较低误差作为可部署增益。

## 真实退出、收尾故障与有限独立核验

原冻结协议c42e0a4c…三源保持原字节。worker3528920/UID1012/startticks152201766完成680个CAL cache一次SHA核验、340个mask一次核对、6918段与所有18表；科学段6.247928秒/CPU6.391480秒，RSS49,696,768 B，原恒等117996检查最大差1.665334537e−16，预定abs2e−12+rel2e−11门未变。源已成功flush/close表、写COVERAGE/COMPLETED，随后finally第二次flush已关闭CSV触发ValueError，原实际Popen.wait **EXIT1**（6.423150秒）。不能因为已有COMPLETED就改称原进程正常退出。

原源、[FAILURE](results/FAILURE.json)、[真实EXIT1](results/EXIT.json)、SUPERVISOR_FAILURE和全部表原件保留。新finalizer只读检查18CSV finite/NA/列/行数及48426带键/6918段键、封每表SHA，0cache/FFT/NN；原科学source不改。其进程3530181真实[EXIT0](results/finalize_v02/EXIT.json)，外层0.715171秒/内部0.672815秒，CPU0.671852秒。新close幂等修正只在TextIOWrapper内存IO测试，首个StringIO模拟因语义不同失败并保留旧源/V01_FAILED，未据此放宽科学门、未重读717MB缓存或重算频谱。

后处理V02门明确要求“原计算完成+原EXIT1+收尾EXIT0+封表身份”，不是伪造原EXIT0。实际标量图文后处理3530450真实Popen.wait0、1.567210秒，内部1.432481秒，0科学cache/FFT/NN。全部五canonical图已实际查看。

协调独立audit_v02实际PASS：760356检查最大差1.110223025e−15，固定门abs2e−11+rel2e−9。范围为预定四family各首record首3840段×两来源×三seed=24个原cache段的独立直接残差FFT/偏差，及全部6918段CSV关系与record/person/family/fixed49/LOFO/宏汇总；**不是全部原cache频谱重算，也不重放专家NN**。原科学EXIT1、新finalizer EXIT0、当前audit真实EXIT0分开保留；audit仅修就绪门接受联合证据，原数值门和点检范围未改变。外层11.28699秒/科学段11.147342秒、CPU11.298478秒/RSS165,335,040 B，0NN/优化/VAL-test-外部读。实际原回执见[coordinator audit](coordinator_audit_v02/COMPLETED.json)。

## 成本、交付和下一证据门

本轮只增加CPU描述性诊断：一次读取/核哈希680个既有CAL资产共717,055,552 B，无GPU、0专家推理/优化/闭式尺度或新缓存副本。原执行/收尾/后处理/独立audit成本如上分列，不将旧D33的297专家+18门或D35训练算成本轮新增，也不隐去它们是得到当前缓存所必需的历史继承成本。纯合成238检查约0.005035秒；IO小测试和布局未单独可靠计时，明确不填估计。原科学根在receipt前18,022,723 B、加入图/轻量ZIP后实际根约25.8MB，仍在32MiB内；表内所有NA计数0。段带CSV最长293 B，全部其他宽表最大299 B，低于冻结上限512；不保存FFT/信号数组。

46份白名单文件、ZIP47成员/7,219,741 B，SHA ab99536ccd87426f593cb6a83e0fa58fc3cbec03c69897f334124c7c87946f77，CRC与每文件大小/SHA实际通过；补充图3/4 V02独立保留。结构化全段/人/record/family/偏差表在[完整tables](results/tables/)和[轻量包](LIGHT_RESULTS_V01.zip)，本地没有NPY/NPZ/PT、目标/预测波形或权重/norm/a,b。协议、来源schema/列次序/原cache与上游审计身份可追溯。

技术与交付判定 **PASS_WITH_LIMITATIONS**：通过联合收尾和有限独立审计，原EXIT1不被重写，实际独立范围见[协调结果审阅](COORDINATOR_RESULT_REVIEW.md)。本轮建立了误差时间尺度的可信描述，但高残差谱相关与共有−target混杂，尚缺“合法EEG能预测剩余误差”的证据。不能据此马上新训频带loss/gate、挑频段、在VAL加权或把它当超C/K的方法。当前未新增任何模型，下一科学矩阵由协调据完整图文另定；[探针可行性](NEXT_SCOPE.md)只用JSON条件核算、0新数组读取或拟合。性能、独立泛化和创新goal未完成。

## 附表：全部18来源×seed×方法总功率

'''
    body+=md(table('results/report_v01/TOTAL_POWER_BY_SEED.csv'),[('来源','source',''),('seed','seed',''),('方法','method',''),('target功率','total_target_power','.9f'),('残差功率','total_residual_power','.9f'),('残差/target','residual_target_ratio','.9f'),('T/W残差谱相关','signed_TW_residual_spectral_corr','.9f')])
    body+='\n\n## 附表：七预定频带、等seed能量描述\n\n先等seed平均能量后比值，不是三seed比值的平均；两来源target功率相同。频带编号0–6按正文固定顺序。\n\n'
    body+=md(table('results/tables/EQUAL_SEED_MEAN.csv'),[('来源','source',''),('带','band',''),('target功率','target_power','.9g'),('T残差比','err_T_target_ratio','.9f'),('W残差比','err_W_target_ratio','.9f'),('C残差比','err_C_target_ratio','.9f'),('有符号谱相关','signed_residual_spectral_corr','.9f')])
    body+='\n\n## 附表：全部预定family留出（人员分母可能改变）\n\n'
    digest=json.loads((ROOT/'results/figure_layout_v02/COMPLETED.json').read_text())
    body+=md(digest['leave_one_family_out_total'],[('来源','source',''),('seed','seed',''),('移除family','removed_family',''),('剩余人数','remaining_people',''),('C残差比','C_total_residual_target_ratio','.9f'),('有符号谱相关','signed_residual_spectral_corr','.9f')])+'\n'
    (ROOT/'REPORT.md').write_text(body,encoding='utf-8')
if __name__=='__main__':run()
