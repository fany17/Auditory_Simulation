"""D48 complete Chinese formatting of existing light JSON/CSV; no tensor reads."""
import csv,hashlib,json
from pathlib import Path
WORK=Path(__file__).resolve().parents[1]
RUN=WORK/'reports/pub_01/s03/incremental_continuity/shared_long_window_complement/run01'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def table(values,keys):
    out=['| '+' | '.join(keys)+' |','| '+' | '.join('---' for k in keys)+' |']
    return '\n'.join(out+['| '+' | '.join(str(v[k]) for k in keys)+' |' for v in values])
def save(name,text):(RUN/name).write_text(text,encoding='utf-8')
def main():
    done=read(RUN/'COMPLETED.json');ex=read(RUN/'EXIT.json');assert done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait']
    rules=rows(RUN/'RULES.csv');pairs=rows(RUN/'PAIR_SUMMARY.csv');stories=rows(RUN/'STORIES.csv');ps=rows(RUN/'PAIR_STORIES.csv');pp=rows(RUN/'PAIR_PEOPLE.csv');ledger=read(RUN/'report_v01/COST_LEDGER.json')
    primary=[x for x in pp if x['right']=='C6'];assert len(primary)==96
    text='''# D48：共享长窗E与共享T/W在两个既有支持的固定互补

2026-12-04。**原两支持完整真实退出，预冻结独立审计通过。固定九专家ETW9在两个支持的整体r和MSE均优于原共享C6，保留为探索性能候选；并非所有强参考、所有人或目标组都改善，也不是新盲测、个人E的外部确认或SOTA。** 两支持分别报告，绝不pool成总分或总排名。

EXTERNAL（ds004408，19人380条）：C6 r=0.197086998821 / MSE=0.170116693478；ETW9为 **0.212736656049 /0.169828711784**，Δr=+0.015649657229、ΔMSE=−0.000287981693。EW6的r更高至0.217463973004，但MSE=0.169330098246仍略差于W3的0.169263062609；九专家也未全面超过这个六专家替换系统。

HELDOUT（Sparr，13人75条）：C6为0.172902256463 /0.280699008812；ETW9为 **0.184388627868 /0.279961729423**，Δr=+0.011486371405、ΔMSE=−0.000737279389。ET6整体MSE更低于ETW9，EW6的MSE又略差于C6，不能以最高r忽略其他指标。

ETW9−C6的个人r：external 17正2负、heldout 13正0负；MSE仍分别10/19人与5/13人变差。旧ds004408和旧test_heldout均已在早期实验评分；这里是 **POST-HOC EXPLORATORY / PREVIOUSLY EXPOSED**，不是新的独立SOTA确认。普通固定波形均值和额外成员不构成方法创新，科研goal ACTIVE。

## 1. 研究问题、共享角色与原暴露

[D47](../../long_window_seen_complement/run01/REPORT.md)确认个人E组合相关性跨记录改善但MSE未改善；本轮按[唯一D48决定](../../long_window_seen_complement/run01/COORDINATOR_NEXT_DECISION.md)，只检验另一套**共享**E/T/W系统的固定组合。E只来自D44三个共享L_E selected，绝不把Sparr个人模型指派给19个外部人或13个留出人；结果不确认D45/D47个人适配的外部有效性，也不与个人VAL绝对分数作同训练口径排名。

EXTERNAL全部19人380记录、20clip在D15/D41已经访问和评分，20clip来自既有叙述内容，不是20个独立来源。HELDOUT13人/75条与原TRAIN/VAL人员、记录不重叠，但旧test_heldout曾在D10/D42评分；9个target组仅8个source_family，audiobook_14_1/_2共享family。未见训练人不等于研究者没看过测试成绩。

只冻结原七规则和每支持14配对，两个支持的source/预算在看本轮任何新结果前共同冻结。没有根据EXTERNAL表现改HELDOUT，没有增加比例、K、head选择、人员/seed筛选、置信区间、bootstrap/LOFO、fit或尺度。原D46/D47及更早报告/归档保持；所有患者/STN、新数据/模型下载、服务器Git或自动PR合并边界不变。

## 2. 两支持的身份、输入和6480旧桥

原D41协议8ee7700f…的380条/760 waves+valid，原D42协议1ce42d20…的75条/150容器，共910个515620148B。每个FP64 waves七列严格为T1024/T2026/T31415/W1024/W2026/W31415/target，valid为原bool正Hann mask；目标只取原第7列，不打开原target文件、音频/Mel、TRAIN/CAL/VAL/seen数组。旧T/W无新NN或标定。

prepare按旧manifest可信SHA对910容器各核一次后stamp复用。455原processed EEG按原D41/D42可信input stamp，record/person/group/common长度与CACHE_MANIFEST逐项同序，不重新大文件全hash。原D41已经对380 processed EEG和20目标实际核原SHA；原D42的身份/旧缓存历史gold SHA缺失与后置历史桥边界沿原报告保留，本轮不把当前hash误称全链历史gold。

两支持T3/W3/C6全部6480原块（2964+3516）先按原abs1e−12门复算，r最大1.66533453694e−16、MSE最大2.22044604925e−16。[BRIDGE](BRIDGE.json)全量持久成功后，才加载任一E权重或打开任一EEG；不是只桥第一支持后边看新分数边处理另一支持。全桥阶段1.424231秒，没有按结果改源/门或重新选择支持。

EXTERNAL原processed EEG已是64×N FP32，沿旧128→64模板、坏道/CAR/.5HzHP/64Hz和整record无标签gain，不重新空间映射、滤波或估gain。旧gain使用全record未来EEG、离线/transductive；物理硬件gain和同步仍UNVERIFIED，fixed lag0不证明同步。HELDOUT则按原二维方向先裁commonN，再raw转FP32、原TRAIN channel norm运算后转FP32，绝不套外部gain。不同数据域的幅值/目标处理差异保留，不能把MSE变化直接归因某个网络机制。

两支持逐条保存原input/record映射，沒有打开其他角色或完整Signals loader。输入有限性、旧cache dtype/shape、有效样本数和nonfinite拒绝均显式；不会把NaN相关性静默变0，真正零方差r0但MSE保留。

## 3. 原共享E、物理尺度与固定七公式

E只有D44 `L_E_seed1024/2026/31415/SELECTED.pt`，选中epoch8/10/9，每网络628131参数。三个共享模型在原426TRAIN训练、原49VAL选点，非当前外部/留出标签选择，不使用D45个人权重或任何新个人适配。prepare对3weight/3affine/2norm按旧可信SHA各一次，连910缓存共918资产，之后只复用stamp。

原EEG norm SHA2ed88be6…与两个旧T/W协议相同；D44 TRAIN target norm fe09c318…只用第0 envelope坐标，count24107520。每seed先逆原target mean/std，再原TRAIN正仿射a,b一次，最后三seed物理mean3成E3，没有外部目标统计、新gain、新a,b或二次校准。norm/a,b/weights从不回传本地。

30秒1920点从0无重叠完整瓦片、record内B8；真实[N−1920,N)末输入只补尚未覆盖后缀，不padding、不预测Hann混合、不跨record。eval/no_grad/FP32、TF32/AMP关闭，三头随完整模型计算，但性能规则仅fused。local理论RF2041点、另有全30秒注意力，不是独立短窗控制；旧T/W最大权限约±190/±124点，外部gain自身又看整record未来，不能把收益单独归为在线因果或连续历史机制。

固定记e/t/w为各组三seed物理均值：T3=t、W3=w、E3=e、C6=(t+w)/2、ET6=(e+t)/2、EW6=(e+w)/2、ETW9=(e+t+w)/3=(e+2*C6)/3。ETW9不是halfC6halfE3，更不是均r。各条为一个单一系统，没有三个独立seed重复；3/6/9专家、原参数/读出/上下文/训练费用不同。

## 4. 两支持主表与双指标反例（图1）

![图1：两个支持七系统双指标](report_v01/01_TWO_SUPPORTS.png)

图1上EXTERNAL、下HELDOUT，左r越高越好、右物理MSE越低越好，虚线C6。EXTERNAL绿色EW6 r最高，但其MSE仍高于W3；ET6 r高于C6而MSE更差。HELDOUT三新组合r均高C6，但EW6的MSE略差C6，ETW9虽r最高，MSE不胜ET6。MSE的细微差异以精确表为准，不因为柱肉眼接近就写等同或显著改善。

'''
    text+=table(rules,['support','rule','expert_members','people','r','MSE'])
    text+='''

E3在两个支持的整体r都高于C6，MSE却都更差，说明单看r与幅值误差会得到不同排序；这不是校准机制已被证明。EXTERNAL ET6相对E3均r反而降低约.00207788，ETW9在external又同时不胜EW6的r/MSE。不能将“三类神经输出都有信息”的直觉变成所有组合都优的结论，更不据本轮重新去掉某一成员或改权重。

## 5. 全28配对与个人层面的反例（图2）

![图2：完整19人和13人配对](report_v01/02_ALL_PEOPLE.png)

图2上19人、下13人，左新规则−C6的r（正有利），右MSE（负有利）。每人先平均自己的原记录/块再参与人宏，颜色对应三固定新公式；同一subject跨多个record/target存在，因此PEOPLE/PAIR_PEOPLE的group显式为ALL_TARGET_GROUPS，不能假设每个人只属一个故事再分组。

'''
    text+=table(pairs,['support','left','right','people','delta_r','delta_MSE','positive_r','negative_r','zero_r','lower_MSE','higher_MSE','equal_MSE'])
    text+='''

EXTERNAL相对C6：ET6 r16正3负，但MSE仅4人降低、15人更差；EW6 r17正2负、MSE12降7升；ETW9 r17正2负，整体MSE虽下降，仅9人降低而10人更高。整体人宏的下降可以由少数幅度较大的个人改善抵消多数较小上升，不能写“多数人双指标均改善”。

EXTERNAL更严格的W3幅值参照：EW6比W3 MSE+0.000067035637，8人降11人升；ETW9比W3 MSE+0.000565649175，5人降14人升。九成员比六成员EW6的r低.004727316955、MSE高.000498613538，14人r更低；不能仅凭成员更多预设性能最好。外部sub001/sub015相对C6的三新组合r均出现负例，不能按人选择例外权重。

HELDOUT相对C6：ET6 r11正2负、MSE8降5升；EW6 r11正2负、MSE6降7升；ETW9 r13正0负、MSE8降5升。ETW9相对ET6的均r更高而MSE+0.000309756207，7人MSE更差，故也不是全面支配ET6。完整14配对/支持全部保留，没有按其中某个指标只截最佳两条。

## 6. 原目标组的异质性与人宏（图3）

![图3：全部20clip与9目标组](report_v01/03_ALL_TARGET_GROUPS.png)

图3上原20clip、下9target，每个group先对该组内每个人的块均，再对该组人等权；不是复用“全记录的人分数”后错误按单一story分人，也不是把长记录/多块的人赋更高权重。两支持的目标组均存在重复人，20clip和9target不当独立来源；audiobook_14_1/_2仍共享family。

EXTERNAL三新公式对C6的组Δr全20组为正；MSE却明显不同：ET6有19组更差，仅clip08降低；EW6全20组降低；ETW9有17组降低、clip02/06/20三组更差。全组均r正也不能消除全人表的反例或推出未观察新来源稳定性。

HELDOUT ET6组Δr有8正1负，podcast_33为−0.000702174465（绝对组r不是负）；EW6/ETW9九组Δr均正。MSE更差的组：ET6为audiobook_14_2（+0.000038805758）与podcast_35（+0.001442744296）；EW6为podcast_34/35/36，约+.00209271/+.00434724/+.00414683；ETW9为podcast_35/36（+.001524196293/+.000256533728）。完整203组结果与406组配对在附录/CSV，不按好看的组决定部署公式。

这些是现有固定模型输出的操作性互补与数据域异质性，未做新残差谱、校准、特征或神经机制实验；不能据r/MSE或group方向证明额外信息、长记忆、幅值校准或通道适配中的哪一步导致差异。后续不因反例自动加新比例/尺度/epoch。

## 7. 一次E推理、真实退出和完整来源成本（图4）

![图4：实际新推理与组件成本边界](report_v01/04_ACTUAL_AND_INHERITED_COST.png)

图4左是每个完整系统3/6/9共享专家，中是本轮E在两个支持的record B8调用1140/972，右为科学总wall56.377734秒、E神经前向累加8.795106秒、真实Popen.wait57.120090秒。神经前向只是总过程的一部分，不包含全部EEG读取/规范、权重/规范载入、旧桥、缓存/表写入等；这不是统一部署延迟/FLOPs/吞吐或跨架构等算力测量。标题提醒继承成本不免费，但没有把旧训练等算力画成当前柱，账本另列。

实际只载入3个共享E权重并跨1365个model-record复用，不是1365个不同模型或新fit。两支持E合14910真实1920窗/2112调用/28627200输入sample-times，含1365真实尾，455个EEG各读取一次。EXTERNAL对应1140model-record/7524窗/1140调用/14446080点，HELDOUT为225/7386/972/14181120；所有计数与冻结相等，0新T/W NN、optimizer、尺度或权重搜索。

三weight加载秒分别.127761/.019722/.018073，原E前向累加与当前阶段IO不混；科学CPU17.025775秒，峰RSS1836187648B/CUDA reserved207618048B，根收尾前79806006B，保护界未越。每支持manifest的38.800465/13.269831秒包含其输入/预测/保存阶段，不是纯NN秒，也不含其后所有评分写表，不能拿两数拼为完整科学wall。

两套FP64 E3分别35399758/37060878B，其中payload35308536/37042856B（合72351392B），header等另计；SHA分别22d10f18…/48dc7ca9…。各支持p000…按旧rows顺序，manifest记录index/record/person/group/输入stamp、共同三weight/原norm/尺度来源；不复制旧T/W，不存三seed完整预测或七套全波形。原E3、455EEG/910旧缓存、weights/norm/a,b仍只留2203。

必要共享权重链（唯一阶段计一次，不按455记录或14规则重复相乘）：

'''
    costs=[dict(stage=v['stage'],fits=v['fits'],actual_updates=v['actual_updates'],worker_seconds=v['worker_seconds']) for v in ledger['inherited_TW_shared']['inherited_stages']]
    costs.append(dict(stage='E shared original3',fits=3,actual_updates=ledger['inherited_E_shared']['updates'],worker_seconds=ledger['inherited_E_shared']['worker_seconds']))
    text+=table(costs,['stage','fits','actual_updates','worker_seconds'])
    text+='''

所用三个共享E共555480更新/10233.395502秒，已包括原selected完整TRAIN正仿射部署29.696211秒；没有D45个人模型的78757/80729更新继承。T另需固定Ccap27次岭解/编码统计及原预处理，表中的训练更新不同算子/窗口，不是统一计算量。原D41/D42 T latent/readout与W缓存已经支付历史推理成本，当前0新T/W NN不是实际完整3/6/9专家免费部署。

完整D44研究campaign仍是6fit1110960更新/20947.717271秒及4个丢弃工程更新，三个EM未初始化本轮E，但科研账本不能抹去；D43群体FT曾选择−1原initial，阴性研究费与实际共享W权重来源分账。原HP/CAR/重采样、模板映射、数据存储与全record gain等也有旧成本。这张必要链表不穷尽D1–D48搜索成本，也不把所有未用实验当当前模型祖先。见[成本账本](report_v01/COST_LEDGER.json)、[共享训练旧来源](SHARED_TRAINING_COST_REFERENCE.json)、[D41](../../shared_c6_external/run01/REPORT.md)、[D42](../../shared_c6_heldout/run01/REPORT.md)与[D44](../../long_window_joint_acoustics/run01/REPORT.md)。

## 8. 技术验证、有限独立范围和科学裁决

三实际runtime与协议d147f674…、40源/小资产、918资产一次SHA及455可信EEG stamp在科学前冻结并逐字节匹配。frozen有一条继承错误提示文字Original48，实际协议/循环455正确，保留原冻源不为无功能影响文字另开版本或测试；本轮没有准备/正式失败、自动重试或恢复。

必要纯mock3688666/UID1012/t160372923真EXIT0/.198411秒：EXTERNAL与HELDOUT不同raw转换、错dtype/方向/support/非finite拒绝，同人多record/不等块的全局和组内人宏手算、两个支持同名subject不pool。原D47/D46模型、尾拼接与七公式直接复用，无新真实工程pilot或完整旧审计。prepare3688783/t160375489真EXIT0/.950200秒，原声明预算/源/输入身份全精确。

唯一parent3689765/t160392283与worker3689766/t160392290均UID1012，自身PREIMPORT四核0–3/be77/协议一致；COMPLETED passed、worker truePopen.EXIT0、SUPERVISOR_EXIT passed，原二进程已退出。全6480桥先行/两支持顺序与预算完整，未读第一支持成绩改第二支持。所有原日志/身份/退出保留，未把D态或瞬时GPU利用率当失败重启。

协调预冻结audit source dfdabc78…未改，实际worker3690003/UID1012/t160400725，真实Popen.EXIT0。601306检查覆盖全15120块/224人/203组、28配对/448人/406组、6480桥及完整来源/预算，score最大3.330669e−16。仅预定原EXTERNAL第一record前5完整瓦片9600点及HELDOUT第一record前8瓦片15360点，各三seed一次，总6调用39窗；两E3点检最大均2.220446e−16，在原score abs1e−12与NN atol/rtol1e−5门通过，0重训/标定。

独立科学3.915588354秒/CPU4.288538349秒、父wait4.320054258秒、RSS1127071744B；与正式推理、原训练和0NN制图成本分账。不是455记录全EEG重放、所有中间checkpoint或独立架构实现复算。见[实际数值审阅](COORDINATOR_NUMERIC_REVIEW.md)及其原COMPLETED/真实EXIT链接。执行者completion-gated四图后处理只JSON/CSV，3690480真EXIT0/父wait2.043432秒，0数组/NN/校准；31白名单轻量文件ZIP1287730B逐SHA/CRC后镜像，没有模型/预测/norm回传。

裁决：**技术/交付PASS_WITH_LIMITATIONS；ETW9在这两个既有支持整体r/MSE均优C6，保留探索候选，但不称全面支配所有参考/个体/目标组。** EXTERNAL EW6更高r但MSE不胜W3，HELDOUT EW6 MSE不胜C6，ETW9不胜ET6的heldout MSE；所有正负例共同限制结论。旧测试/外部暴露、原VAL选点、不同目标幅值域、模板/gain未来信息、单系统seed依赖及不同架构预算都不因阳性消失。

这是共享模型在既有跨人/跨数据域条件上的探索证据，不能冒称D45个人方法的外部确认、新盲测、因果长连续机制、创新或SOTA。当前不新增比例、gain、尺度、训练或其他数据支持，科研goal ACTIVE。先完成全文/四图实际终验、精确提交和完整zongjie；下一科研矩阵未授权，只能根据协调之后唯一具体决定接续。

## 9. 完整表和个人/目标组附录

'''
    inventory=[dict(table=n,rows=count,source=f'[完整CSV]({n})') for n,count in done['table_rows'].items()]
    text+=table(inventory,['table','rows','source'])+'\n\n### A. 全203目标组结果\n\n'+table(stories,['support','rule','group','people','r','MSE'])
    text+='\n\n### B. 全406目标组配对\n\n'+table(ps,['support','left','right','group','people','delta_r','delta_MSE'])
    text+='\n\n### C. 三新规则对C6的全部96个人配对\n\n'+table(primary,['support','left','right','subject','group','delta_r','delta_MSE'])
    text+='\n\n其余352个人配对、全部15120块和原6480桥均完整保存在CSV；四图只是可读汇总，没有截断原轻量证据。另有标量PAIR_STORIES正负整理[GROUP_COUNTEREXAMPLES](GROUP_COUNTEREXAMPLES_V01.json)，只分类已有行，不是新增评分/支持/诊断/统计显著性。原source、mock/prepare、真实退出、1365组件推理成本/输入读取与实际独立回执一并封存；科学载荷仍在2203。执行者四canonical已逐张实际查看，不声称浏览器渲染或尚未执行的后续结果。\n'
    save('REPORT.md',text)
    save('REVIEW.md','''# D48 执行者复核

## Technical validation

原两支持唯一run真EXIT0，全部6480旧桥先于任一E权重/EEG，3共享权重复用1365model-record/14910窗/2112B8/28627200点，455原EEG；八表15120块/224人/203组、28宏/448人/406组完整。原规范/三TRAIN正仿射只施加一次，0fit/新T/W NN/新gain/标定；原target/TRAIN/CAL/VAL/seen未读。40源/918资产onceSHA/455stamp、pure真EXIT0、原精度/尾拼接/同人多record组宏均核。

协调预冻601306检查真实PASS/EXIT0，全已有缓存/评分/来源预算；scoremax3.33e−16，严格两个原首record共6调用39窗有限NN点检E3 max2.22e−16，0重训/新尺度，非全EEG/独立架构复算。执行者只JSON/CSV四图制图，逐张实看清楚，31轻量文件白名单逐SHA/CRC；预测/权重/norm/a,b全留2203。

## Acceptance validation

技术PASS_WITH_LIMITATIONS，固定ETW9两支持整体r更高且MSE更低于C6的性能候选保留；不声称所有比较全面优越。EXTERNAL ETW9 .212736656049/.169828711784，HELDOUT .184388627868/.279961729423；分别17正2负/13正0负个人r，10/5人MSE变差。EXTERNAL EW6 r最高但MSE略差W3，HELDOUT EW6 MSE略差C6；ETW9相对ET6的heldout MSE更高。原28配对与全部人/目标组反例未删除。

## Parent consistency

SS07/PUB-01公开/2203边界不变，两支持不pool；共享系统不冒充个人E外部确认。ds19人20clip同一既有叙述与旧test_heldout13人9目标/8family均已暴露，原VAL选点/离线gain/同步和幅度域未验证、3/6/9成员/窗口预算不同限制保留，不称创新/新盲测/SOTA，goal ACTIVE。D47及旧档保持。本轮全文/四图终验与完整归档另按实际回执，当前后续科研尚无授权，不因阳性自动增加拟合/权重搜索或新支持。
''')
    save('NEXT_SCOPE.md','''# D48 后续边界

两个共享系统支持的固定七规则/十四配对完整真EXIT0、有限独立审计PASS。ETW9两支持整体r/MSE均优C6，但external EW6更高r且仍不胜W3的MSE、heldout EW6 MSE差C6、ETW9 MSE差ET6；个人和目标组负例完整保留。这是旧暴露支持上的共享模型探索，不确认个人E外部泛化，也不构成创新/新盲测/SOTA。

先封本轮完整八表/四图/全文、真实推理与继承成本、精确提交和zongjie。原source、norm/a,b、公式、两个支持不再按结果修改，不追加gain/比例/seed/人选择、训练或目标域校准。下一科研矩阵当前未授权；仅根据协调随后基于完整证据的唯一具体决定继续，goal ACTIVE，不自动打开其他数据/旧test/外部或新模型。
''')
    print(json.dumps({n:hashlib.sha256((RUN/n).read_bytes()).hexdigest() for n in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md']}))
if __name__=='__main__':main()
