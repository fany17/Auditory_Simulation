"""D47 local Chinese formatting from verified light scalars only; no numerical arrays."""
import csv,hashlib,json
from pathlib import Path
WORK=Path(__file__).resolve().parents[1]
RUN=WORK/'reports/pub_01/s03/incremental_continuity/long_window_seen_complement/run01'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def table(values,keys):
    out=['| '+' | '.join(keys)+' |','| '+' | '.join('---' for _ in keys)+' |']
    out+=['| '+' | '.join(str(r[k]) for k in keys)+' |' for r in values];return '\n'.join(out)
def save(name,text):(RUN/name).write_text(text,encoding='utf-8')
def main():
    report=read(RUN/'report_v01/COMPLETED.json');ledger=report['ledger'];done=read(RUN/'COMPLETED.json');assert done['passed'] and read(RUN/'EXIT.json')['exit_code']==0
    rules=rows(RUN/'RULES.csv');pairs=rows(RUN/'PAIR_SUMMARY.csv');stories=rows(RUN/'STORIES.csv');ps=rows(RUN/'PAIR_STORIES.csv');pp=rows(RUN/'PAIR_PEOPLE.csv')
    primary=[x for x in pp if x['right']=='C6'];assert len(primary)==144
    text='''# D47：固定长窗E组合在原同人另一记录的评价

2026-12-04。**七系统/十四配对完整真实退出，预冻结独立核验通过。相关性改善在旧seen另一记录保留，但D46的整体双指标优势没有迁移。** C6 r=0.217269384528 / MSE=0.266400897174；ET6为0.222680255231 /0.275727763869，EW6为0.217646432151 /0.277161380797，ETW9为 **0.224191628218 /0.270785689017**。三种新组合的整体r都较高，整体MSE却都更差，不将相关性阳性写成全面优于原强参考。

ETW9−C6的Δr=+0.006922243690、ΔMSE=+0.004384791843；45/48人r较高，仍3人较低、30人MSE更差。ET6/EW6分别39/42人MSE更差；EW6在podcast22与31相对C6的组Δr为负，ET6和EW6五story的MSE都更差。这是已暴露旧test_seen上的 **POST-HOC INTERNAL EXPLORATORY** 跨记录证据，同人个人模型，不是新盲测/外部验证、方法创新或SOTA，goal ACTIVE。

## 1. 唯一科学问题与授权边界

[D46完整结论](../../long_window_complement/run01/REPORT.md)中三个固定等权组合在原VAL整体r/MSE都优于C6。本轮按[唯一D47决定](../../long_window_complement/run01/COORDINATOR_NEXT_DECISION.md)，把相同七个公式与全部14配对应用于同人另一条旧seen记录，不根据本轮结果换比例、seed、checkpoint、人员、story或规范。所有E/T/W权重都已固定，0新fit/标定/闭式解/权重搜索，旧D46报告/归档不变。

原69条seen仅48条与现有个人模型严格同人，缺sub-001，不读取其余21条填batch或补人。当前48人与原49VAL有一人缺失、记录/内容不同；不能直接相减两个支持的绝对均r当作纯跨记录损失，也不能称这49/48人为独立两队列。seen已在多轮历史评分，26人的对应source_family曾在个人TRAIN出现；当前冻结七公式并不抹除前序开发暴露，也不等于未见人/全未见来源。

旧TRAIN/VAL原数组、原独立target、其他21seen、heldout、ds004408、音频/Mel、患者资料全部关闭。允许的数字载荷只有48个既有processed EEG、96个旧D40 waves/valid缓存、144个D45个人selected E和原norm/固定TRAIN尺度；没有数据/模型下载或新信号预处理。

## 2. 旧输入身份、全桥先行与原物理尺度

原[D40协议](../../personal_c6_seen_transfer/run01/PROTOCOL_V01.json)38446980…固定48条记录/596块/2288592有效点；commonN共2404407。waves为FP64七列T1024/T2026/T31415/W1024/W2026/W31415/target，目标只从第7列取；valid为原bool正Hann评分支持。96个容器137063487B，原record/person/顺序/commonN/columns均逐项匹配，未重读原target。原D40 phase/其他21记录的身份仅作元数据追溯，不对E重用T的原192窗口相位或重新读其余人。

先T3/W3/C6的所有1788原块按绝对1e−12门复算，r/MSE最大差均1.66533453694e−16。全部成功后持久[BRIDGE](BRIDGE.json)，才导入E模型、加载selected或打开EEG；不是先看到新分数再补控制桥。首次桥科学耗时.434383秒，原source/门未因新成绩改变。

E权重源为原D45 606b7219…，48人×三seed1024/2026/31415共144个selected（有11个−1起点回退）。每个选中来自同人的原TRAIN/VAL适配，无49→其他人指派。prepare按旧COMPLETED SHA实际核权重一次，随后stamp复用；原D44两norm与三个正仿射同样一次SHA核。旧EEG按D40可信stamp精确绑定，不借新目标成绩补输入身份证明。

薄loader只打开EEG，先按64通道方向取到[N,64]，裁原commonN，再raw转FP32，以原TRAIN mean/std按原dtype运算后转FP32，完全承接D44顺序。没有原全Signals loader，因此不会顺带打开envelope或Mel；非finite直接拒绝。原规范并非用当前seen统计，也无全record新gain适配。

30秒1920点从0起完整无重叠瓦片，record内B8；不满尾用真实输入[N−1920,N)且只补尚未覆盖后缀，不padding/改N/跨record或做预测Hann平均。原正Hann mask只用于评分。eval/no_grad、FP32、TF32/AMP关闭，完整L_E628131参数，三头共同产生但只保留fused这一预定性能分支。

每seed fused先逆原target mean/std，再施加该seed原TRAIN正仿射a,b一次，最后三个物理波形均值成E3。没有针对seen重拟a,b、个人尺度或再施加一次原校准；现成T/W也不重新标定。[CACHE_MANIFEST](CACHE_MANIFEST.json)只列record/weight/原统计路径和SHA，实际权重/norm/a,b/E3预测均只留2203。

## 3. 七个单一系统与完整主结果（图1）

记t=T3、w=W3、e=当前固定E3。C6=(t+w)/2，ET6=(e+t)/2，EW6=(e+w)/2，ETW9=(e+t+w)/3=(e+2*C6)/3；ETW9绝不是halfE3halfC6，也不是平均相关系数。前三系统各3专家，C6/ET6/EW6各6，ETW9为9。每条是一个完整系统，三seed已作为同时部署的成员，没有三个独立seed重复可供检验。

![图1：七系统相关性和物理MSE](report_v01/01_SEVEN_SYSTEMS.png)

图1左48人宏r越高越好，右固定旧尺度MSE越低越好，虚线为C6。三根新组合柱r都在C6之上，EW6非常接近；右侧三根却都在C6之上，MSE更差，E3单组更高。图中三/六/九专家明确，不能只截左panel或用r小幅阳性省略MSE。表中精确数值比肉眼细微柱差更可靠，没有统计显著性/置信区间声明。

'''
    text+=table(rules,['rule','expert_members','people','r','MSE'])
    text+='''

评分承接原596个3840块正mask：各块r/MSE→人内块均→48人等权宏，非全点pooled或按块多的人加权。全部七规则同支持，4172块/336人/35story行。真常量r0但物理MSE保留，非finite直接失败，不把NaN改成0。没有新排除规则、校准优化或支持选择。

## 4. 十四配对与全部个体/故事反例（图2）

![图2：全48人和五story反例](report_v01/02_PEOPLE_AND_STORIES.png)

左侧按同一48人顺序，上r差正有利、下MSE差负有利；上轴序号与下轴实际subject一一对应。右侧五story人数4/22/7/6/9，颜色为ET6/EW6/ETW9，不代表seed。相关性大部分正，MSE在podcast对应的人明显向上；少数误差下降不能掩盖多数人或总体变差，也不能据plot自动选人/组部署。

'''
    text+=table(pairs,['left','right','people','delta_r','delta_MSE','positive_r','negative_r','zero_r','lower_MSE','higher_MSE','equal_MSE'])
    text+='''

主对照C6：ET6 Δr+.005410870703、ΔMSE+.009326866695，38正10负r、9人MSE降39升；EW6 +.000377047622/+.010760483623，26正22负r、6人MSE降42升；ETW9 +.006922243690/+.004384791843，45正3负r、18人MSE降30升。相比D46“整体r/MSE均优”，这里是“r优势保留、幅值误差优势未保留”。固定尺度遇跨记录差异可能相关，但没有新标定/残差诊断，不能据这些标量证明失败原因。

其他预定对照也完整：ET6相对T3的r为48/48人更高，整体MSE反而更高，27人更差；ETW9对T3整体MSE+0.000092667876，虽31人MSE降低、17人升高，总体仍略变差。ETW9对W3整体MSE亦更差。对E3，三个组合MSE都更低，但E3本身弱于C6，这不构成通过强参考门。

ETW9对ET6与EW6整体r较高/MSE较低，但对ET6的r仍18人下降、4人MSE更差；对EW6有4人r下降、4人MSE更差。七系统不相互逐人支配，不用本轮数据挑公式或为某人改权重。

'''
    text+=table([x for x in ps if x['right']=='C6'],['left','right','group','people','delta_r','delta_MSE'])
    text+='''

ET6与ETW9五组r均正，EW6在podcast22/31相对C6的组Δr为负。ET6/EW6五组MSE全更差；ETW9只有audiobook_2_2略降，另四组均升，其中三个podcast分别约+.01370/+.00797/+.00848。此批每个人只属一个story，人员与内容混杂，不是跨story同人设计；组差不能当纯内容机制或独立family随机重复。原48个人共享各自训练史，不能将336人表行或672配对行当独立人数。

## 5. 新增推理、实际部署与继承成本（图3）

![图3：三六九专家和原调用几何](report_v01/03_DEPLOYMENT_COST.png)

图3按完整48条记录若实际部署的专家数量/组件调用/输入sample-times列出。当前只新增E，T/W已经在D40计算，不能因缓存复用把未来完整系统说成仅一个E3成本。T原global64、W连续块/halo、E recordB8/1920，调用数和输入点不是统一FLOPs、实测部署延迟、吞吐或能耗；六成员也不等参数/时间权限/监督预算。

'''
    text+=table(rows(RUN/'report_v01/DEPLOYMENT_GEOMETRY.csv'),['rule','expert_members','NN_calls','input_points','components'])
    text+='''

原T3为1314调用/16126272输入点，W3为1800/7623909，E3为561/7344000；完整C6为3114/23750181，ET6为1875/23470272，EW6为2361/14967909，ETW9为3675/31094181。E local理论RF2041点并有整30秒注意力，旧T最大±190点、W±124点；当前没有用独立短窗控制分离长历史/表征与容量，普通混合不能当机制创新。

原正式科学worker12.307194秒/CPU7.388956秒，真实Popen.wait12.982748秒；E前向累加2.485229秒、权重载入1.559019秒，仅为当前阶段计时，不能相加替代总wall。峰RSS1392250880B/CUDA reserved182452224B，根收尾前21550540B，原4GiB/256MiB/1200s保护界未越，不是ETA或人工调度后的推测。

实际48个EEG读取/144model-record/3825个1920窗（含144真实尾）/561调用/7344000输入点均与协议精确一致，0新T/W NN、optimizer、标定或权重搜索。E3一个FP64 NPZ19246798B，其中payload19235256B、header等11542B；SHA bb0e0c49…，p000…p047沿原D40行序，保存时不复制七套波形/三seed全预测。原96缓存137063487B及144权重/2norm/3affine均留2203，只有轻量白名单结果/静态图回传。

继承训练按所用48人和共享起点计一次，不按七规则或每条record再乘：

'''
    costs=ledger['inherited_TW']['inherited_stages'];costrows=[dict(stage=x['stage'],fits=x['fits'],updates=x['actual_updates'],worker_seconds=x['worker_seconds']) for x in costs]
    for name,key in [('E shared original3','inherited_E_shared'),('E personal48 x3','inherited_E_personal48')]:
        v=ledger[key];costrows.append(dict(stage=name,fits=v['fits'],updates=v['updates'],worker_seconds=v['worker_seconds']))
    text+=table(costrows,['stage','fits','updates','worker_seconds'])
    text+='''

T/W四项44228921更新/946067.183390科学worker秒，另有T固定Ccap27次岭解/原统计等费用，非免费。所用E共享555480更新/10233.395502秒（已含selected完整TRAIN正仿射部署29.696211秒），个人48人的144fit为78757更新/1701人epoch/8158.161069秒，11个−1照样支付完整已尝试轮次。原D45全49人实际80729更新/8321.239795秒，缺sub001的1972更新/163.078726秒是既付研究费但不重复放进当前48权重链。

原D40生成T/W缓存还支付T18.037067秒/W9.641924秒组件推理；当前没有重做。完整D44研究campaign是六fit1110960更新/20947.717271秒及4丢弃工程更新，其中三个EM没有初始化本轮E，也不能从全研究成本抹去。原特征/norm/数据预处理、旧阴性D43等是既付研究费用；必要checkpoint链与全部研究campaign不同。这张表不穷尽D1–D47项目成本，不把不同阶段更新当同计算单位。见[完整账本](report_v01/COST_LEDGER.json)、[旧T/W来源](HISTORICAL_TW_COST_REFERENCE.json)与[D45完整成本](../../personal_long_window/run01/REPORT.md)。

## 6. 技术记录、原失败与有限独立核验

原input_v01 mock真实EXIT0（3684348/UID1012/t160205490，1.339906秒），复用D46七公式/十四配对、masked列、异人宏与有限性；新增原raw双方向/裁剪后FP32再规范、1920/1921/4000/15360/15361的B8与真实尾坐标、固定物理尺度一次及七个错误反例。只mock算术，0真实数组/模型前向/optimizer，不冒称真实工程。

首次prepare读取旧CACHE_MANIFEST.input_stamps时误用完整EEG路径键，实际KeyError/EXIT1，未生成协议/打开科研数组/执行NN。实际键为eeg_path字段，而原protocol.inputs才按完整路径；原input_v01/pure/失败全保留。V02只修driver该键和当前PROTOCOL_V02标签并绑定订正回执，run/synthetic数学字节不变，不重跑pure/真实工程，也不把EXIT1改写成成功。

V02 prepare3685019真EXIT0/.840706秒，原协议2b61c991…、312源小资产/245次实际SHA资产/48原EEGstamp，源与本地逐SHA一致；旧数组/权重只hash一次后stamp复用，不做无界审计。实际唯一parent3686081/t160231197、worker3686082/t160231202，均UID1012，PREIMPORT/STARTED四核0–3/be77/协议一致。根COMPLETED passed、worker truePopen.EXIT0、SUPERVISOR_EXIT passed，原二进程已退出，未正式失败/重试/恢复。

协调预冻结audit实际worker3686384/UID1012/t160236044，真实Popen.EXIT0；161073检查覆盖全部4172块/336人/35story及14宏/672人/70story、1788桥、144身份和预算。score最大差3.330669e−16。严格只预定sub002首B8各seed一次，3次/24窗，E3首15360点最大差2.220446e−16；没有重拟合或新标定，不称全EEG、全部144模型或独立架构公式重放。

独立科学2.077753秒/CPU2.293573秒、父wait2.567840秒，RSS1083211776B/CUDA159383552B；与原正式推理和0NN标量制图分账。见[实际数值审阅](COORDINATOR_NUMERIC_REVIEW.md)及其链接的原COMPLETED/真实EXIT。执行者另做的completion-gated标量图文仅JSON/CSV/成本引用，postworker3686839真EXIT0、父wait1.317221秒，不再解码EEG/预测/target/权重或规范，不把它称第二轮独立神经验证。

## 7. 裁决、证据边界与后续

**技术/交付PASS_WITH_LIMITATIONS；固定ET6与ETW9相关性跨记录优势保留，但全面双指标性能门NO_GO。** EW6的相关性整体收益极小且22人/两个story负，三种新组合MSE都不胜C6，不能用最佳r掩盖。原a,b与模型仍固定，本轮不据seen重新调尺度/比例、早停或训练；MSE变化机制仅是待证假说，未追加残差谱/校准实验。

同48人、旧seen已有暴露、源family重叠及原个人VAL选点，限制独立泛化；D46与D47不同支持/缺一人，不能当匹配随机两组。七个单系统、专家数/时间权限/训练预算不同，不是三seed独立重复或同算力。普通集成阳性不等于新机制/创新/SOTA，科研goal ACTIVE。

当前完整报告/三图/全部表先交协调实际终验，再精确提交并zongjie封存。下一授权仅既有共享T/W缓存能否配D44共享E的0数组metadata接口核查，**共享E不是这48人的个人E**，不把它冒称个人方法外部确认；具体执行须按随后唯一决定，目前不打开旧heldout/ds外部数组或新NN/fit。

## 8. 完整表和主反例附录

'''
    inventory=[dict(table=n,rows=count,source=f'[完整CSV]({n})') for n,count in done['table_rows'].items()]
    inventory.append(dict(table='DEPLOYMENT_GEOMETRY',rows=7,source='[完整CSV](report_v01/DEPLOYMENT_GEOMETRY.csv)'))
    text+=table(inventory,['table','rows','source'])+'\n\n### A. 全35条story结果\n\n'+table(stories,['rule','group','people','r','MSE'])
    text+='\n\n### B. 全70条story配对\n\n'+table(ps,['left','right','group','people','delta_r','delta_MSE'])
    text+='\n\n### C. 三新规则对C6全144个人反例\n\n'+table(primary,['left','right','subject','group','delta_r','delta_MSE'])
    text+='\n\n其余528个人配对与全部4172块逐值保存在完整CSV，没有删除或截断。所有原source、mock、prepare失败/V02订正、身份/退出、轻量ZIP/清单、144推理成本与实际独立回执一同封存；E3/信号/模型/规范/a,b仍只留2203。三canonical图执行者已逐张实际查看，不声称浏览器渲染或后续尚未执行的外部结果。\n'
    save('REPORT.md',text)
    save('REVIEW.md','''# D47 执行者复核

## Technical validation

原唯一144model-record/561B8/3825窗/7344000点、48EEG和96旧缓存，1788桥先于E权重/NN，全部真EXIT0；4172块/336人/35story与14宏/672人/70story完整。原input_v01 pure EXIT0，首次metadata键错误prepare EXIT1保留；V02仅driver字段/协议标签修复，run/synthetic不变，312源/245资产/48stamp与本地字节核过。0fit/校准/新T/W NN/原target/其他21/heldout外部读取。

协调预冻161073检查真实PASS/EXIT0，全部已有缓存/评分/配对与144来源/预算，scoremax3.33e−16；严格sub002三B8/24窗有限E点检max2.22e−16，非全EEG/所有144模型重放，0重训/尺度。执行者标量制图仅JSON/CSV，三canonical逐张实际查看，轻量白名单30文件/644388B ZIP逐SHA/CRC通过；原数组/权重/规范/a,b/E3留2203。

## Acceptance validation

交付PASS_WITH_LIMITATIONS，r跨记录保留而完整双指标性能NO_GO。ET6/EW6/ETW9整体r均高C6但MSE均更差，ETW9 .224191628218/.270785689017；45人r正3负、30人MSE升。ET6/EW6各39/42人MSE更差；EW6 pod22/31相对C6的组Δr为负，ET6/EW6五story MSE都升。所有7/14与个人/story反例完整，无结果后重标定或比例搜索。

## Parent consistency

SS07/PUB-01公开/2203边界不变。旧seen暴露、同人/来源重叠、个人VAL选点、不同模型容量/未来权限/预算与单系统三seed依赖明确，不称创新或独立SOTA，goal ACTIVE。D46封存不改。当前下一范围仅共享E+旧T/W外部/heldout接口的0数组metadata；未授权数值/NN/fit，正式后续需唯一具体决定。全文/三图协调终验和zongjie实际归档另记，未提前声称浏览器渲染。
''')
    save('NEXT_SCOPE.md','''# D47 后续边界

原七系统/十四配对完成且有限独立审计PASS。ET6/ETW9的相关性跨记录优势保留，但全部三个新组合整体MSE不胜C6；不据旧seen重拟a,b、调权、挑人/seed或新增训练，不把r阳性写成双指标/独立SOTA。先完成全文三图终验、精确提交和完整归档，D46原包不改。

下一仅0数组/0NN/0fit接口事实：已存D41 ds004408与D42 heldout共享T/W物理缓存，能否直接配原D44三个共享L_E selected，沿原通道/规范/固定a,b与30秒真尾。只核旧源/metadata/旧暴露及一次E部署预算/保存大小；不是当前个人E外部确认，也不是新数值读取许可。不打开该两支持的EEG/目标/预测数组、不下载/新训练；后续只能根据随后协调唯一实际决定，goal ACTIVE。
''')
    print(json.dumps({n:hashlib.sha256((RUN/n).read_bytes()).hexdigest() for n in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md']}))
if __name__=='__main__':main()
