"""D45 complete Chinese report formatter; consumes only already computed lightweight scalars."""
import csv,hashlib,json
from pathlib import Path
WORK=Path(__file__).resolve().parents[1]
RUN=WORK/'reports/pub_01/s03/incremental_continuity/personal_long_window/run01';R=RUN/'report_v01'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(name):
    with (R/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def md(values,keys):
    def fmt(x):return f'{x:.12g}' if isinstance(x,float) else str('—' if x is None else x).replace('|','/')
    return '\n'.join(['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']+['| '+' | '.join(fmt(x.get(k,'')) for k in keys)+' |' for x in values])
def save(p,s):p.write_text(s.strip()+'\n',encoding='utf-8')
def main():
    s=read(R/'COMPLETED.json');done=read(RUN/'COMPLETED.json');ledger=s['ledger'];p=read(RUN/'PROTOCOL_V01.json')
    means={x['method']:x for x in s['means']};shared=means['MINUS1_fixed_fused'];selected=means['SELECTED_fixed_fused'];last=means['FINAL_fixed_fused'];ensemble=means['PERSONAL_E3'];c6=means['C6']
    report=f'''# D45：30秒 envelope-only 网络的完整个人适配

2026-12-04。**原49人×三seed的147项fresh个人适配已完成，{done['epochs']}个完整epoch、{done['updates']:,}次新优化更新，全部真实退出成功。** 原共享E的三seed人宏r={shared['r']:.12f}，个人selected={selected['r']:.12f}，末轮={last['r']:.12f}；fixed原TRAIN尺度MSE依次为{shared['MSE']:.12f}/{selected['MSE']:.12f}/{last['MSE']:.12f}。唯一PERSONAL_E3三专家波形系统r={ensemble['r']:.12f}、MSE={ensemble['MSE']:.12f}，强个人C6参考r={c6['r']:.12f}、MSE={c6['MSE']:.12f}。结论必须同时看以下T/W、个体、故事和MSE反例，不能用−1保护下共享增益单独宣布无偏泛化或SOTA。

总体结论是**共享→个人的内部适配确有更高选中r，但没有整体超过原个人T/W，单一E3亦未超过强C6：主性能门NO_GO。** 对T只有seed1024略高，其余两seed较低；对W三个seed均较低。当前没有SOTA或创新完成证据。

本轮选回共享起点−1共 **{done['selected_minus1']}/147** 项。−1是预先允许的合法候选，selected不劣于原起点的相关性具有选择规则保障；它不是新独立test确认。所有支持仍是反复开发的内部VAL，普通个人FT、三seed集成或SHINE-inspired自写适配都不是已经证明的新机制/方法创新，科研goal保持ACTIVE。

## 1. 唯一科学问题与输入边界

D44共享L_E尚没有原T/W已具有的同人适配。本轮只补这个训练口径缺口：从D44三个L_E SELECTED分别初始化49人，原D29个人TRAIN列表共305条（每人只自己的记录）、每人原VAL一条，共49条。原752个60秒块/2887631有效点、记录ID/顺序/commonN/target/mask不变。没有加入L_EM、Mel权重/特征、蒸馏、新门、残差校正或新架构，没有下载、新音频/特征生成，也未打开任何旧test_seen/test_heldout/ds004408或患者资料。

[D45科学决定](../../long_window_joint_acoustics/run01/COORDINATOR_NEXT_DECISION.md)、[输入绑定](PROTOCOL_V01.json)、[结果前审计计划](COORDINATOR_AUDIT_PLAN.md)、[D44完整原结果](../../long_window_joint_acoustics/run01/REPORT.md)。原D29 INPUTS SHA f433f21f…；现有64Hz预处理EEG，不是新native raw EEG。D44的全局EEG/target规范和三个原TRAIN正仿射a,b逐项固定，**0新个人规范/全局标定/个人标定/VAL标定**，0 Mel特征载荷或原音频读取。旧target norm文件仍按原11维容器加载，但本角色只使用envelope均值/std，另外十维未用于输入、监督或损失。

## 2. 保持哪些模型与优化条件

完整628131参数L_E均参与适配；原30秒/1920输入、TRAIN hop960、B8和各人真实尾批不变。三个输出头fused/local/context及PCC目标fused+.1local+.1context、平滑方差1e−8、clip5、FP32/AMPoff/TF32off和原true-tail部署沿D44，不重写冻结模型。local的八层k9/dilation1…128理论RF2041点约31.9秒，本身不是独立短窗控制；三头共同训练，context更强不能独立证明连续历史机制。

每人新AdamW lr3e−5 / WD.01 / betas(.9,.999) / eps1e−8，固定为共享初值十分之一，没有多个lr试跑。plateau保持max/factor.5/pat2/threshold0abs/cooldown0/minlr1e−7/eps1e−8，先step一次−1本人基线r，再每个完整epoch后step本人VAL r。最多21完整轮，连续5完整轮无严格提升停止；候选−1、0…20，最早严格最大，tie保更早。原21/pat5不是根据这批结果新定的。

每人每epoch无放回排序SeedSequence([seed,45,actual_integer_subject_id,epoch])，dropout采用同四元组+[1]的稳定uint32派生流，不依赖Python hash、slot或队列时序。验证eval/no_grad，CPU/CUDA RNG逐位验证未消耗。每人完整缓存只有本人TRAIN+VAL，不载原426/49全群体缓存。

每全49人一轮17505窗/2221个个人B8更新，不同人的尾批分别保留；3seed×21上限139923更新/1102815窗/2117404800目标点呈现。该30秒监督与T/W原512/hop6监督的有效点/optimizer预算不同，不能把“同305记录”写成完全同训练量或等算力架构消融。30秒未来上下文仍为离线权限，非在线因果或与旧T±190/W±124相同未来范围。

## 3. 起点、尺度、存储及真实选择

每项−1直接按原record键取D44 selected三头FP64物理缓存，不新增一整轮共享NN。用本人原目标和原Hann正mask将三头raw及固定尺度fused逐块完整桥接，预定abs1e−12门，没有按结果放宽。全部原始与fixed值保留；规范/a,b只从服务器旧资产加载，既有可信SHA在prepare实际各核一次，之后只复用未变stamp。

训练/部署保持原0-origin1920不重叠完整输入，非整数尾用真实[N−1920,N)且只接原未覆盖后缀，无padding/跨record或预测Hann混合。评分仍是原Hann正支持，finite严格检查，真零方差r0；先块均、再人均、再49人等权宏平均，而非全点pooled r。固定原a,b只用于fused的物理MSE，raw三分支和未重新标定的末轮都单列。正仿射的尺度可能不再适合个人输出，也不允许事后另拟a,b补MSE。

保存CURRENT（model/best_model/Adam/plateau/RNG/真实epoch+末step）、SELECTED/FINAL及两best/两last bank；新CURRENT原子fsync/replace提交前旧引用bank不覆盖。fresh-only，不自动恢复/重试。若selected=−1，SELECTED容器直接字节复制旧共享SELECTED，保留完全相同SHA，不将torch序列化差异误写成网络不同。完整输入/权重/协议/初始/selected/last/cache身份可追溯；所有权重/预测/规范/a,b只留2203。

## 4. 主性能与强参考（图1）

![图1：个人性能与强参考](report_v01/01_PERFORMANCE.png)

图1两panel为r与fixed物理MSE。前四组是同一49人上三seed标量分数的均值，末三组是单一三/六专家波形系统；不能把它们当相同模型数量或独立重复。原个人T/W从已发布D30的人表复用，C6从D39 FULL人表复用，没有重放其NN或重新调权。原共享E3也只读D44已发布标量。是否达到更强性能门以全部以下比较为准，而不是只对共享E的选点保护优势。

'''+md(s['means'],['method','seed_rows','r','MSE'])+'''

不同规范/训练目标、个人监督窗口密度、模型上下文、继承训练与专家数量均披露；同752评分支持不等于等预算。个人E3需每人三选中网络，C6为同人T/W各三网络，不把147/294套已保存个人checkpoint误当每次对单个受试者的推理成员数。

## 5. 147条实际轨迹与−1选择保障（图2）

![图2：全部实际适配轨迹](report_v01/02_ALL_TRAJECTORIES.png)

三panel各一个seed、每panel49条本人的完整VAL轨迹，相对本人共享−1作差；点表示实际选中epoch，包括−1。selected非负主要是候选包含共享起点所保证，不是无偏泛化检验。最后epoch有时可低于基线或选中值，本报告不隐去末轮，也不据此临时增加轮数、改patience或调lr。各人早停时点不同，图线终止处是实际完整epoch而非缺失填零。大部分蓝线先上升后平缓/回退，少数落到起点以下并被−1保护。均末轮r.207498200137仍高于均起点.191921216183，但低于均selected.210044737325；这保留实际训练变化，不将全部改善归为必然的选点非降，也不把同一开发VAL的末轮比较升级为独立泛化。

在线TRAIN PCC objective、梯度clip前norm、lr_used/lr_next、排列SHA、实际更新/窗数/VAL调用与wall均在完整[EPOCHS.csv](report_v01/EPOCHS.csv)；它们是权重变化中的按窗加权在线目标，不是每epoch固定权重重评分，也不能单独推断Adam方向或唯一退化原因。实际停止为144项触达pat5、5项触达21轮上限，其中2项重叠，即142纯pat5+2双边界+3纯cap=147，不能相加成149；selected epoch20仅1项。当前冻结21/pat5有界结果不等于全部全局充分收敛，也不排除别的未执行方案；本轮不据阴性另开网格或延长原fit。

## 6. 对共享和原个人T/W的同人差异（图3）

![图3：逐人三seed均值差](report_v01/03_PEOPLE.png)

图3各线为每人先取三seed标量差的均值，上r、下fixed MSE；不是三seed波形系统。SHARED_E是同seed、同人的原起点，T/W是原同seed个人专家。r正有利、MSE负有利；即使总体r或MSE更好也不代表每个人都更好，不从阳性人重组部署。49人和三seed复用、开发暴露保留，不把147个模型当147个独立受试者或独立重复。

'''+md(s['pairs'],['reference','seed','people','delta_r','delta_MSE','positive_r','negative_r','lower_MSE','higher_MSE'])+'''

相对共享每seed r有46/45/45人严格提高，分别3/4/4人不变，对应11个−1；每人先均seed后48人正、1人不变。MSE却没有r的保护：2026总体反而+0.000572611237；三seed均值后37人MSE更低、11人更高、1人不变。相对T，均r差−.004095857405、均MSE差+.002953101391，虽然32/49人的MSE更低，但少数较大变差抵消多数较小降低。相对W的r与MSE均更差，均值人r30负19正、MSE30升19降。上述个体异质性不是按人选版本的许可。

## 7. 故事与人群混杂（图4）

![图4：五story反例](report_v01/04_STORIES.png)

图4按固定五个story汇总每人seed均值差，人数6/23/4/7/9。每人在VAL只属于一个story，这是人与内容混杂，不是跨story同人；多个seed也不增加独立story数。全部正负方向保留，不将某一故事收益升级为内容因果机制，不用story决定哪个模型部署。

'''+md([x for x in rows('GROUP_PAIRS') if x['seed']=='seed_mean'],['reference','seed','story','people','delta_r','delta_MSE'])+'''

在seed均值层面，相对共享五组r均正；对T仅两个audiobook组略正、三个podcast组负；对W五组r全负。MSE方面book13_2对T/W大幅更低，而podcast21/30大幅更高，book5_2对W也略更高。该模式说明总体和多数人结论可相反，不能仅保留有利audiobook或把固定尺度差异认定为唯一机制。

完整60个seed/均值×story比较保存在[GROUP_PAIRS](report_v01/GROUP_PAIRS.csv)，逐人147配对均值/441 seed配对完整。没有新增bootstrap显著性、按故事删人后重选点或对旧VAL做新权重网格。

## 8. 唯一PERSONAL_E3的配对边界

所有三seed selected的固定尺度物理fused预测等权1/3，复用同次已保存VAL预测，0新增NN/标定/权重搜索，不挑seed或在E与C6间另混合。PERSONAL_E3的两种对照为共享E3及强C6，下面是49人配对，不把一个三网络系统说成三次独立验证。

'''+md(s['ensemble_pairs'],['reference','people','delta_r','delta_MSE','positive_r','negative_r','lower_MSE','higher_MSE'])+f'''

个人E3 r={ensemble['r']:.12f}，共享E3={means['SHARED_E3']['r']:.12f}，C6={c6['r']:.12f}。任何整体比较都需保留逐人98配对和五story的反例，并披露3/6专家、不同原训练/上下文/适配方式与旧VAL选点暴露。即使跨过一个开发性能门，也不因此宣称独立SOTA、机制或方法创新；若未跨过则封存该具体方案，不自动扩训练。

对共享E3虽整体r提高.019458875913，49人仍有1人r更差、1人相同；每个成员选中r非降并不保证波形平均后每个人的相关性也非降。对强C6整体r−.009874841950、MSE+.009831377570，14人r高/35低，23人MSE低/26高。该具体单系统未过强门，不能将共享E3提高改写成已超强候选。

## 9. 实际成本和继承训练（图5）

![图5：实际成本与选点分布](report_v01/05_COST_AND_SELECTION.png)

图5左是每fit实际更新与科学wall，中为实际执行完整epoch人数分布，右为selected含−1的人数分布；不是用139923硬上限或21轮当实测成本。每人停止规则与实际执行尾批完整，初始缓存桥不增加NN。

新实际优化 **{ledger['new_updates']:,}** / **{ledger['new_epochs']:,}完整人epoch** / **{ledger['new_train_windows']:,}窗** / **{ledger['new_train_points']:,}输入及目标呈现**。科学worker wall和 **{ledger['new_worker_seconds']:.6f} s（{ledger['new_worker_seconds']/3600:.6f}h）**，CPU和{ledger['new_CPU_seconds']:.6f}s，真实Popen.wait和{ledger['Popen_wait_seconds']:.6f}s；queue {ledger['queue_seconds']:.6f}s，不将不同重叠区间混加或写成GPU活跃时间。实际VAL {ledger['validation']['windows']:,}窗/{ledger['validation']['calls']:,}调用/{ledger['validation']['input_points']:,}输入点。

累计CURRENT写入{ledger['checkpoint_bytes']:,} B、保存{ledger['checkpoint_seconds']:.6f}s，报告前root存量{ledger['root_bytes_before_report']:,} B；累计IO不是持久占盘。峰RSS{ledger['maximum_RSS']:,} B、CUDAreserved{ledger['maximum_CUDA_reserved']:,} B；2→4→8只按自身身份/完整owncache/首真实B8及资源，0中途性能准入。每fit4CPU/RSS4GiB/CUDA4GiB、GPU保4GiB/SATA保64GiB/根8GiB，6h-fit/48h-queue是保护上限，不是ETA或实际训练量。

直接继承三个D44共享E完整训练 **{ledger['inherited_used_shared_updates']:,}更新 / {ledger['inherited_used_shared_worker_seconds']:.6f}s worker**，其原TRAIN尺度部署与标定已在这些fit成本中，不重复相加、也不当免费。完整D44研究campaign实际{ledger['whole_D44_campaign_updates']:,}更新/{ledger['whole_D44_campaign_worker_seconds']:.6f}s worker，另4个丢弃工程更新；其中三个EM并未被D45拿来初始化，必须区分“当前checkpoint来源链”与“已付研究campaign”，不能把未用EM成本隐去或全塞入所用E权重链。旧EEG/envelope预处理与规范来源同样不是新成本为零的证明。

强参考的训练账本亦不能记为零：以下是[D30已公布继承表](../../fixed_fusion_diagnostic/run01/REPORT.md)原有阶段数值，按实际完成三seed全链列示，不是我方本轮重新训练或等算力换算。

| 参考既有阶段 | 已公布更新数 | 已公布分阶段elapsed秒和 | 边界 |
| --- | ---: | ---: | --- |
| T共享三阶段 | 3081065 | 14558.728 + 4401.034 + 10496.215 | CLIP/读出/全局FT分阶段，不是一个等价optimizer |
| T个人D29 | 9240069 | 444992.540 | 全147实际成本，非selected前缀 |
| W共享D27 | 14230800 | 204459.611 | 三个完整initial训练，非只计所选77/77/104轮 |
| W个人D27 | 18290061 | 282897.005 | 全147实际成本 |

原强T/W/C6所用唯一阶段合计44841995更新，另有27个Ccap岭解与历史工程/统计/复算；不把六成员相同继承阶段重复乘，也不穷尽整个项目历史搜索。不同窗口/损失/优化器及更新单位不能用总更新数直接断言算力效率。上表为参考链，**不是D45的权重继承链**；D45只继承前述D44 E权重/规范/固定尺度及其成本。

本轮0新真实工程/个人规范/音频/Mel特征/标定/旧test/外部；标量后处理不解码权重或预测数组。完整成本与所用参考表SHA在[COST_LEDGER](report_v01/COST_LEDGER.json)，147项完整成本/所有实际轨迹均保留。

## 10. 独立验收与完整来源

原每项自身PID/UID/startticks与true Popen.wait EXIT0绑定；rootCOMPLETED/EXIT0、全部147fit及finalizer真实退出成功，原parent实际退出。原4runtime/协议SHA{sha(RUN/'PROTOCOL_V01.json')}不变。准备对11个既有权重/缓存/规范/系数原件实际SHA一次，383原EEG/目标stamp；0信号大文件重hash。CPU纯合成包括hand-enumerated grid、稳定subject流、−1/tie/pat5、真尾、3839点手算raw/fixed MSE（差0）、错cache键拒绝、双bank/CURRENT原子边界；0真实信号/NN/optimizer。

协调原预冻独立audit已实际PASS/truePopen.EXIT0：worker3678525/UID1012/ticks159880296，371037checks。完整27824保存块行、全147轨迹/状态/Adam/固定尺度、11个−1精确原件与唯一E3全部覆盖；预定sub001三seed selected/last共6个B8有限NN、48窗，评分max1.7763568394e−15、NN差0。科学17.183249秒/CPU23.850288秒/父wait17.641983秒，0训练/新标定。见[实际原回执](coordinator_audit_v01/server_mirror_v01/COMPLETED.json)、[真实退出](coordinator_audit_v01/server_mirror_v01/EXIT.json)、[数值审阅](COORDINATOR_NUMERIC_REVIEW.md)和[结果前计划](COORDINATOR_AUDIT_PLAN.md)。这不是全部原EEG、独立架构公式或所有中间epoch的NN重放，执行者不重复审计、不重新拟合规范或a,b。技术通过、开发性能与全文终验是不同层次，未把普通个人FT当创新。

完整中文每幅图已在图文生成后实际查看；所有缺陷需保留原V01、限定布局修订，不因图文收束增加科学矩阵。下列14表、147原始轻量记录/全epoch/完整退出和服务器only资产manifest通过显式白名单归档，PT/NPY/NPZ/norm/系数/信号不回传Windows。旧失败/历史证据保留，不改原D44源和数据。

## 11. 全量标量附录

'''
    report+=md([dict(table=n,rows=count,source=f'[完整CSV](report_v01/{n}.csv)') for n,count in s['rows'].items()],['table','rows','source'])
    report+='\n\n### A. 全37条宏结果（raw分支与fixed尺度分开）\n\n'+md(rows('MACRO'),['seed','state','head','r','MSE'])
    report+='\n\n### B. 全147项执行与选点结果\n\n'+md(rows('CASES'),['seed','subject','epochs','selected_epoch','updates','initial_r','selected_r','final_r','initial_fixed_MSE','selected_fixed_MSE','final_fixed_MSE','wall_seconds'])
    report+='\n\n### C. 全147个人配对均值（各49人×三参考，非波形集成）\n\n'+md(rows('PAIR_PEOPLE_MEAN'),['reference','subject','story','delta_r','delta_MSE'])
    report+='\n\n### D. 全98条单一E3系统配对\n\n'+md(rows('ENSEMBLE_PAIRS'),['reference','subject','story','delta_r','delta_MSE'])
    report+='\n\n完整逐epoch和逐块大表以CSV完整交付，不在HTML截断其原始文件；上图只是可读汇总。D45科学矩阵到此封存，后续唯一决定需协调根据完整证据另行记录，当前不自动追加训练、Mel/权重网格或旧test。\n'
    save(RUN/'REPORT.md',report)
    save(RUN/'REVIEW.md',f'''# D45 执行者完整复核

技术/交付建议 **PASS_WITH_LIMITATIONS**；预定相对强T/W/C6主性能门 **NO_GO**，goal ACTIVE。最终独立全文/五图终验另记，不提前冒称归档通过。

## Technical validation

147项完整原矩阵、真实worker和parent/finalizer EXIT0已齐，{done['updates']}更新/{done['epochs']}完整人epoch，−1回退{done['selected_minus1']}。协议/实际终态/严格最早最大/尾批与VAL预算由完成门核对，0新增真实工程/规范/标定。个人selected不劣共享的r是−1候选保障，不构成独立泛化。旧VAL重复暴露、同人三seed依赖、story与person混杂、3/6专家和30秒未来权限不匹配均保留；整体未过原个人T/W及强C6主门，性能NO_GO。

## Acceptance validation

全部37宏/1813人行/27824块/185story行、全epoch/147cost、个人对共享及原T/W441配对/147均人/60story、唯一E3对共享E3和C6的98配对完整。raw三头与fixed-fused分开；0新a,b，fixed尺度不合个人输出也不补拟。local RF2041且共同训练，非短窗/历史独立控制。继承三个E全训练与完整D44六fit campaign分账，不把未用EM权重称当前初始化，也不隐去已付研究成本。

五canonical图已在实际生成后逐张查看：图1r/MSE强参考，图2全部147真实轨迹含−1，图3同人正负与少数MSE大变差，图4五story混杂，图5实际早停与成本/选点分布可读。本执行者报告不冒充协调独立数值审计或最终全文终验。协调原预冻audit实际371037检查通过/trueEXIT0，全147保存状态/27824评分行与限定六B8/48窗点检，评分max1.77636e−15/NN0；不是重新校准、全部EEG或中间epoch重放。科学阳性与技术PASS不同，普通微调/集成不是已具ICML新意/SOTA，goal ACTIVE。

## Parent consistency

原公开数据/SS07范围不变，患者FORBIDDEN，2203唯一计算，所有载荷/参数留2203。完整结果包括阴性与人/story/MSE反例，后续仅协调唯一决定，不因本轮结果扩lr/epoch/Mel或开放旧test/外部。
''')
    save(RUN/'NEXT_SCOPE.md','''# D45 后续边界

原147个人E矩阵完整结束，当前只收束全标量/五图/中文正文、真实独立验收与来源归档。当前没有获准的新科学矩阵；原21/pat5/−1结果不触发追加epoch/lr/Mel/人或seed选择。旧test/外部、患者与新数据保持关闭。

下一应依据完整对个人T/W及强C6的配对与成本，而非仅共享起点选点保护下的改善。单一三专家E3与六专家C6、30秒未来权限、个人适配目标/预算和反复开发VAL均需保留限制。普通微调、分支表现或固定均值不等于新机制/创新/SOTA。协调实际全文终验后另定唯一范围，执行者不提前开fit或新NN。
''')
    print(json.dumps({n:sha(RUN/n) for n in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md']}))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':main()
