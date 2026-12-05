"""Format complete D46 scalar evidence; all calculations and plots were on2203."""
import csv,hashlib,json
from pathlib import Path
WORK=Path(__file__).resolve().parents[1];RUN=WORK/'reports/pub_01/s03/incremental_continuity/long_window_complement/run01';R=RUN/'report_v01'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(name,post=False):
    with ((R if post else RUN)/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def md(values,keys):
    def fmt(x):return f'{x:.12g}' if isinstance(x,float) else str('—' if x is None else x).replace('|','/')
    return '\n'.join(['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']+['| '+' | '.join(fmt(x.get(k,'')) for k in keys)+' |' for x in values])
def save(p,s):p.write_text(s.strip()+'\n',encoding='utf-8')
def main():
    done=read(RUN/'COMPLETED.json');s=read(R/'COMPLETED.json');p=read(RUN/'PROTOCOL_V01.json');ledger=s['ledger']
    report='''# D46：长窗E与原强T/W输出的固定互补诊断

2026-12-04。**原固定七系统和十四配对已完整成功退出，独立全缓存核验真实通过。三个新公式在这批旧开发VAL的整体r与MSE均优于原强C6，保留为内部探索性性能候选；不是新机制、独立SOTA或科研goal完成。** ET6为r=0.243979601713 / MSE=0.232165151748，EW6为0.241957107897 /0.232936359848，ETW9为 **0.247049686683 /0.230865922962**；C6为0.239610235008 /0.233921535836。

相对C6，ETW9的Δr=+0.007439451676、ΔMSE=−0.003055612875；46/49人r更高，仍3人更低、16人MSE更差。三个新系统在podcast21/30的MSE都更差，不能将整体双指标改善写成普遍改善。ET6/EW6虽与C6同为六专家，却仍不是同参数、上下文、训练或算力；ETW9增加到九专家。所有结果 **POST-HOC INTERNAL EXPLORATORY**，普通波形平均不能替代方法创新或新独立泛化证据，goal ACTIVE。

## 1. 为什么在单模型阴性后检验固定互补

D45个人E的单seed均r未超过原个人T/W，E3亦低于C6，但单系统排名不能决定其与别的输出是否互补。本轮唯一问题是在相同物理坐标、相同49人/752块/2887631有效点上，固定加入E3是否改善T/W均值。当前只检验三个明确公式，没有新网络/优化/校准/权重搜索，也没有根据新成绩追比例或选择人群。

来源为[D45后的唯一决定](../../personal_long_window/run01/COORDINATOR_NEXT_DECISION.md)、[冻结协议](PROTOCOL_V01.json)、[D45完整个人适配](../../personal_long_window/run01/REPORT.md)、[原D39固定六专家](../../fixed_multiseed_waveform/run01/REPORT.md)。当前三个新公式在看其新成绩前已冻结，但E/T/W架构、训练/epoch及研究方向经历旧VAL开发，**当前冻结不等于整个设计对VAL盲法**。未启用旧test_seen/test_heldout/ds004408、TRAIN/CAL或患者数据。

## 2. 唯一99缓存与物理坐标

仅D30每人waves/valid共98个旧容器和D45 PERSONAL_E3一个NPZ，可读取数值；合计190802251 B，49条原VAL commonN共2935045点。原D29 INPUTS f433f21f…的subject顺序、record、commonN、target路径身份与每个block不变。D30七列精确为T1024/T2026/T31415/W1024/W2026/W31415/target，FP64物理值，valid为原bool mask；不是标准化后临时配准，也不是以新epoch或不同人的波形补齐。

E3按原subjects严格映射p000…p048，而非任意文件顺序；其SHA11270baa…绑定原D45完成原件。它已经是三个selected个人E各施加旧D44 TRAIN正仿射后的等权物理预测，**不能再次施加a,b**。T/W也已是原物理输出。原EEG/独立target文件、权重/优化器、音频/Mel、任何新的规范/校准统计均未读取；评估目标只来自已核D30缓存第七列。

prepare对99个可信旧缓存实际SHA各一次，之后stamp复用；不循环重hash或新处理原信号。四个旧控制T3/W3/E3/C6的全部3008块先逐项桥接，绝对门1e−12，最大r差2.22e−16、MSE差3.33e−16；BRIDGE持久成功后才开始任何新规则评分。不是边处理桥边看新成绩，原source/门未按结果修改。

## 3. 七个单一系统与固定公式

记t为原三个T物理波形均值、w为三个W均值、e为已经固定尺度的PERSONAL_E3：

| 系统 | 物理预测 | 每个目标人的专家数 |
| --- | --- | ---: |
| T3 | t | 3 |
| W3 | w | 3 |
| E3 | e | 3 |
| C6 | (t+w)/2 | 6 |
| ET6 | (e+t)/2 | 6 |
| EW6 | (e+w)/2 | 6 |
| ETW9 | (e+t+w)/3 = (e+2*C6)/3 | 9 |

ETW9不是0.5*C6+0.5*E3，也不是把r数值平均。每条是一个完整系统，不存在三个独立seed结果：seed已作为各组三个成员同时使用。ET6/EW6的六成员替换控制限制了“只因成员更多”的解释，却没有控制网络容量、时间权限、监督目标或历史训练成本。

评分只在原positive Hann mask：先各块r/MSE、再人内块均、再49人等权宏均，非全点pooled或按窗数给人加权；真常量r0，非finite直接失败。完整752块，每规则同支持，7×752=5264块/343人/35story行。没有根据表现删块、换窗口/人、跨记录或跨未来重新对齐。

## 4. 全七系统主结果（图1）

![图1：七系统双指标](report_v01/01_SEVEN_SYSTEMS.png)

图1左r越高越好、右物理MSE越低越好，虚线是C6；每根柱是一个系统的同49人宏分，标签明确3/6/9专家。原T3/W3/E3单组r约.2288/.2261/.2297；C6为.2396。三个新固定组合全部位于更高r、更低MSE一侧，ETW9整体数值最佳。MSE差较细，应以表中精确值为准，不把图的放大/缩放当显著性检验，也不隐藏旧控制或只报告最大柱。

'''+md(done['rules'],['rule','expert_members','people','r','MSE'])+'''

这里可写“在旧开发VAL相同物理支持的三个预定固定公式都得到整体双指标改善”，不能写“所有人、所有故事、独立数据都提高”。三个公式仍是根据已有开发历史提出的探索比较，取最高ETW9也不是无偏泛化估计。没有新训练/权重搜索并不抹除旧VAL开发暴露。

## 5. 全十四配对与个体反例（图2）

![图2：逐人和故事反例](report_v01/02_PEOPLE_AND_STORIES.png)

图2左49个人的新系统−C6，上r正有利、下MSE负有利；右按固定五story及人数6/23/4/7/9汇总。ETW9的r线大部分为正，仍有三个负点；MSE线在一部分人明显向上，另有少数较大改善，不能从总体MSE降低推出多数幅值/个体一致改善。颜色对应三个固定公式，不表示三个独立seed。

'''+md(rows('PAIR_SUMMARY'),['left','right','people','delta_r','delta_MSE','positive_r','negative_r','zero_r','lower_MSE','higher_MSE','equal_MSE'])+'''

对C6，ET6 r为33正16负、MSE30降19升；EW6为32正17负、MSE32降17升；ETW9为46正3负、MSE33降16升。所有旧基线和新公式两两的预定14条都保留，未按人另选ET6/EW6/ETW9。

ETW9对ET6的r有35人正14负；对EW6的r有42正7负。尤其ETW9相对EW6整体MSE更低，但只有22人MSE更低、27人更高，说明少数较大下降可以抵消多数较小上升；不能把整体更优写成逐人支配。每人有不同checkpoint与数据，49人不等于独立模型随机重启，三组各三seed也不产生额外独立cohort。

相对C6，ET6在podcast15 r变差，EW6三个podcast r都变差；ETW9五组r均正，但三个新规则在podcast21与podcast30的MSE都更差。每个VAL人只属于一个story，所以组间是**人员与内容混杂**，不是跨story重复同人；组均值不能升级成内容机制、稳定跨来源泛化或特定人群部署规则。

'''+md([x for x in rows('PAIR_STORIES') if x['right']=='C6'],['left','right','group','people','delta_r','delta_MSE'])+'''

完整14宏/686人/70story配对作为CSV交付；没有bootstrap、LOFO、额外支持、加权mean或比例网格。下方147条new−C6逐人表只是便于阅读的预定主对照，其余539条也在原完整CSV中，不被删去。

## 6. MSE代数分解，不是EEG机制（图3）

![图3：误差恒等式](report_v01/03_MSE_ALGEBRA.png)

每个原块保存[e,t,w,y]四个sum与十个对称cross-sum，共752行。令三个系统残差q_i=x_i−y，R_ij=mean(q_i*q_j)，mu_i=mean(q_i)，固定权重v，则 MSE=vᵀRv；对角贡献为sum(v_i²R_ii)，交叉贡献为2sum(i<j,v_i*v_j*R_ij)。块偏差平方=(vᵀmu)²，中心化残差方差=MSE−偏差平方。仍按块→人→49人宏权重，**不是对全部样本pool后再算的全局bias²**。

图3左画四个混合系统的对角项、交叉项和总MSE；ETW9对角项更小而交叉项反而更大，二者总和才是其MSE。各系统分量数和权重不同，不能直接把交叉项大小当残差相关或“去相关”程度。右侧是块偏差平方/中心化残差方差堆叠；ET6与ETW9相对C6两部分均更低，EW6中心化方差更低而偏差平方略更高，总MSE仍较低。

'''+md(rows('MSE_DECOMPOSITION_MACRO',True),['rule','people','MSE_from_moments','diagonal_residual_power','cross_residual_power','bias_squared','centered_residual_variance'])+'''

例如C6的bias²约.0233876、中心化方差.2105339；ETW9为.0219076/.2089583。这是对当前物理预测误差的代数解释，不是新增模型或拟合。后处理仅从已存标量矩重构全部5264条MSE，最大与原评分差1.55e−15，原门1e−12通过，未再次读取波形/目标数组或做独立科研审计。

共同−target可显著影响残差的方差/交叉项；因此混合收益支持这些现成输出在本批开发数据上的**操作性互补**，不直接说明额外EEG信息可被学习、长连续历史的因果贡献、神经生物机制或新表示训练目标。没有对原EEG进行新探针/谱/网络实验，也不据此自动增加门控或蒸馏。

## 7. 部署与完整来源成本（图4）

![图4：部署成员与调用几何](report_v01/04_DEPLOYMENT_COST.png)

图4左每个目标人的专家数，中间为整49条输入若实际部署的组件NN调用数，右为输入sample-times。它们来自原T/W推理账本与已核E3 geometry的相加，不是当前缓存计算的新前向，也不是测得的部署延迟。T的global B64、E的record B8/1920、W的连续块/halo及参数量不同，调用数/输入点不能当统一FLOPs或算力效率排名。

'''+md(rows('DEPLOYMENT_GEOMETRY',True),['rule','expert_members','NN_calls','input_points','components'])+'''

C6为3828调用，ET6为2208、EW6为2892，ETW9为4464；数值少并不自动更快。E3未来部署本身需636个B8调用/8985600输入点，T3为1572个原global64调用/19300608点，W3为2256调用/9328167点。ETW9比C6多一个完整E3组件，而非“0成本加法”；标量平均计算之外，每个实际用户还需保留各自3/6/9个神经网络与原规范/尺度。T每专家3372617神经参数另626880固定Ccap系数/偏置，W150433参数，E628131参数，六成员不等于相同容量。

E为30秒离线输入、local理论RF2041点≈31.9秒，并有全窗口注意力；旧T最大未来/过去权限±190点、W±124点，不能以当前增益独立证明连续历史机制。网络、窗口和监督呈现预算、loss及规范路径也不同，ET6/EW6只是同成员数替换控制，未消除这些条件。

本轮科学worker wall1.180366秒/CPU1.181798秒，真实Popen.wait1.531295秒，峰RSS243040256 B；99旧容器身份总190802251 B，不是测量的磁盘带宽。0新NN/fit/标定/闭式解/权重搜索/新波形cache。prepare实际核一次可信payload SHA的wall.567118秒，纯合成wall.194446秒，均不作部署性能样本。标量制图wall1.695249秒，只读JSON/CSV/充分矩，0波形缓存、EEG、独立target、权重或系数解码；不是又一次原缓存评分。

继承成本不记为零，也不按49人或各混合规则重复乘：

| 必要旧阶段 | 已执行更新 | 已公布科学worker elapsed秒 | 范围 |
| --- | ---: | ---: | --- |
| T共享三阶段 | 3081065 | 14558.728+4401.034+10496.215 | 三seed CLIP/读出/全局FT，不同阶段更新非同一计算单位 |
| T个人D29 | 9240069 | 444992.540 | 原全部147个人训练 |
| W共享D27 | 14230800 | 204459.611 | 三个完整initial训练，非只计selected前缀 |
| W个人D27 | 18290061 | 282897.005 | 原全部147个人训练 |
| E共享D44（只所用三E） | 555480 | 10233.395502 | 全60轮/三seed，含原selected TRAIN标定部署 |
| E个人D45 | 80729 | 8321.239795 | 原147适配，0新标定 |

前四项T/W唯一阶段合计44841995更新，T另继承27个Ccap岭解、统计及既有工程/复算成本；它们没有在D46重做。E的三个共享起点与个人阶段同样只计一次。D44完整研究campaign实际还支付了未用来初始化E的三个EM，总1110960更新/20947.717271秒worker及4个丢弃工程更新；D45成本如上。**必要checkpoint链与完整研究campaign不同**，不能抹去阴性EM/D43或其他历史研究费用，也不把所有未用实验都塞进当前权重来源链。这张表不穷尽整个D1–D46研究搜索成本。

原64Hz EEG/envelope预处理、D44固定音频特征/target统计（86.944975科学秒/CPU228.185486秒）、数据存储与旧规范有既有成本，当前零新增不意味着免费。不同阶段更新数不支持等计算结论。当前[成本账本](report_v01/COST_LEDGER.json)、[部署几何](report_v01/DEPLOYMENT_GEOMETRY.csv)、[D30来源表](../../fixed_fusion_diagnostic/run01/REPORT.md)与[D45成本](../../personal_long_window/run01/REPORT.md)明确拆分；未测量统一部署延迟/能耗。

## 8. 技术、独立范围与科学裁决

原protocol fc684f7c…、实际三源/24源小资产与99缓存身份已核；GPU不可见、科学import前CPU0–3/线程4。worker3681618/UID1012/ticks160038571的PREIMPORT与真实Popen.EXIT0一致，SUPERVISOR_EXIT passed，原parent3681611已退出。全桥3008先行、7系统/14配对及752矩计数完全符合冻结。源没有执行中漂移、真实运行失败或按性能重试。

必要纯合成七公式/错halfE3halfC6、波形相关不等于r均值、手算masked列坐标、不齐块的人宏、错块/错dtype/错E3shape/非finite/未知rule五个反例全部通过；0实数组、NN/训练/标定。所有原JSON/CSV/真退出和源码保留，99个原容器只读、未回传Windows；本地只有轻量结构化汇总/静态图/代码，所有权重/规范/a,b/信号保持2203边界。

协调结果前冻结独立audit source790db44f…未改，真实worker3681930/UID1012/ticks160042194，truePopen.EXIT0。256661检查覆盖全5264块/343人/35story、14宏/686人/70story、752矩及3008桥；独立直接系数与评分不导入生产函数。最大score差3.3306690738754696e−16、moment差1.9099388737231493e−11，分别按原score abs1e−12与moment abs5e−8+rel2e−12门通过。科学.839564秒/CPU1.013818秒/外层.965399秒，RSS64118784B，0NN/fit/标定。

见[实际独立数值审阅](COORDINATOR_NUMERIC_REVIEW.md)、[原COMPLETED](coordinator_audit_v01/server_mirror_v01/COMPLETED.json)、[真实EXIT](coordinator_audit_v01/server_mirror_v01/EXIT.json)。这是完整已存物理缓存的数值复算，**不是EEG→专家神经前向重放**；不重复D30/D45上游审计。独立数值PASS不自动代表独立泛化或全文终验，四张图已由执行者逐张实际查看，随后交协调实际读图文。

裁决：**技术/交付PASS_WITH_LIMITATIONS；三个固定公式保留为旧开发支持上的性能候选；创新/SOTA/总goal未完成。** 旧VAL反复开发、E个人epoch在同VAL选择、公式由前序结果启发，七系统单cohort、没有独立seed重复、ETW9额外成员、未来权限不同，限制不能以总体阳性抹去。没有额外比例、bootstrap/LOFO/训练，下一若要旧seen或外部推理/迁移，必须有协调随后唯一具体决定；条件metadata不是新数据读取或NN授权。

## 9. 完整标量表与逐人主反例

原9张CSV及后处理3张CSV全部封存，四图为可读汇总，不截断原表：

'''
    allrows=done['table_rows']|s['rows'];report+=md([dict(table=n,rows=v,source=f'[完整CSV]({"report_v01/" if n in s["rows"] else ""}{n if n.endswith(".csv") else n+".csv"})') for n,v in allrows.items()],['table','rows','source'])
    report+='\n\n### A. 全35个story宏结果\n\n'+md(rows('STORIES'),['rule','group','people','r','MSE'])
    report+='\n\n### B. 全70个story配对\n\n'+md(rows('PAIR_STORIES'),['left','right','group','people','delta_r','delta_MSE'])
    report+='\n\n### C. 全147个新公式对C6的人配对（其余539条亦完整CSV交付）\n\n'+md([x for x in rows('PAIR_PEOPLE') if x['right']=='C6'],['left','right','subject','group','delta_r','delta_MSE'])
    report+='\n\n原矩阵及探索候选到此完整保留；普通已训输出平均与旧开发支持上的排名改善，不完成创新或独立SOTA目标。所有后续必须按新的明确范围继续，不在本轮追加权重或模型。\n'
    save(RUN/'REPORT.md',report)
    save(RUN/'REVIEW.md','''# D46 执行者复核

## Technical validation

原七系统/十四配对唯一进程真EXIT0，24源小资产、99容器190802251B身份，3008旧桥在任何新成绩前完成，原1e−12门不变。5264块/343人/35story、14宏/686人/70story、752矩完整。纯合成七公式、masked坐标、equal-person、不finite及五反例通过，0实缓存pilot/NN/fit/标定/权重搜索/新wavecache。

协调预冻独立256661检查已真实PASS/EXIT0，完整缓存/表键/矩与全部配对覆盖；scoremax3.33e−16，moment1.91e−11按原abs+rel门，0神经重放。执行者只读标量JSON/CSV额外重构MSE恒等式，max1.55e−15；不是独立audit或重复波形评分。四canonical实际逐张看，图1全七r/MSE、图2全人/story反例、图3矩误差代数、图4专家/调用/输入几何可读。参数/99缓存及信号只留2203，显式白名单镜像。

## Acceptance validation

技术/交付PASS_WITH_LIMITATIONS。ET6/EW6/ETW9整体r及MSE均胜C6，保留探索候选；ETW9 .247049686683/.230865922962，但3人r降/16人MSE升，三新规则podcast21/30 MSE均更差。EW6三个podcast r负、ET6 podcast15 r负；不以整体优隐去。ETW9对EW6虽整体MSE更低，27/49人反而更高。七系统无独立seed重复，14预定配对全报，无LOFO/bootstrap/调权。

E3已是固定TRAIN正仿射物理输出，未二次标定；ETW9严格三组各1/3而非halfC6halfE3。MSE对角/交叉及块偏差平方/中心化方差只是恒等式，共同−target不能证明可学EEG或长历史机制。6/6/9专家、原参数/未来权限/训练呈现不同，0当前NN不是部署免费。所用E/T/W来源与完整D44研究费用分账，不按人/公式重复乘继承成本。

## Parent consistency

SS07/PUB-01公开边界不变，旧VAL反复开发、同49人/story混杂、旧个人选点暴露明确POST-HOC INTERNAL EXPLORATORY。普通集成、当前内部强参考提升不等于创新/独立SOTA，goal ACTIVE。当前只图文/归档，后续条件seen metadata不是新NN/数据读取授权，不自动扩模型/权重/外部。最终协调全文和四图终验另记，未提前声称浏览器渲染或归档已完成。
''')
    save(RUN/'NEXT_SCOPE.md','''# D46 后续边界

固定三新公式整体r/MSE均胜旧C6，ETW9为.247049686683/.230865922962；完整七规则/十四配对、人员/story负例与成本保留为探索候选，尚不构成新方法或独立SOTA。原矩阵封存，不在旧VAL追加权重、seed/人员选择、LOFO/bootstrap或新训练。

先完成实际全文/四图终验、精确提交与zongjie完整归档。协调仅以旧metadata准备的48人seen/E推理几何尚不是读取seen或新NN授权；下一实际执行只根据随后唯一决定，不提前开数值。旧test/外部/患者/新数据仍关闭，goal ACTIVE。
''')
    print(json.dumps({n:hashlib.sha256((RUN/n).read_bytes()).hexdigest() for n in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md']}))
if __name__=='__main__':main()
