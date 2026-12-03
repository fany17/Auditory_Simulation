"""Chinese D38 results from scalar mirrors only; no arrays, weights or refits."""
import csv
import json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'reports/pub_01/s03/incremental_continuity/internal_representation_readout/run01';DATA=ROOT/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def text(v):return f'{v:.9f}' if isinstance(v,float) else str(v)
def table(data,columns):
    return '\n'.join(['| '+' | '.join(label for key,label in columns)+' |','| '+' | '.join('---' for key,label in columns)+' |']+['| '+' | '.join(text(r.get(key,'')) for key,label in columns)+' |' for r in data])
def run():
    done=read(DATA/'COMPLETED.json');ex=read(DATA/'EXIT.json');assert done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait']
    extraction=read(DATA/'EXTRACTION_COMPLETED.json');roles=read(DATA/'report_v01/ROLE_SUMMARY.json');lookup={v['role']:v for v in roles}
    selection=read(DATA/'INNER_SELECTION_FROZEN.json')['choices'];pair=read(DATA/'report_v01/PAIR_SUMMARY.json');lofo=read(DATA/'report_v01/LOFO_DESCRIPTIVE.json');df=read(DATA/'figure_layout_v02/COMPLETED.json')['selected_df']
    choices=[dict(family=f,role=role,**v['selected']) for f,group in selection.items() for role,v in group.items()]
    contrasts=[dict(reference=role,delta_r=lookup['TW']['r']-lookup[role]['r'],delta_MSE=lookup['TW']['MSE']-lookup[role]['MSE']) for role in ['C','MEAN','P','T','W']]
    audit='协调已通报独立审计通过，等待本地原回执绑定，不提前替代最终全文/图文审阅。'
    p=ROOT/'coordinator_audit_v01/COMPLETED.json'
    if p.exists():
        a=read(p);ae=read(p.parent/'EXIT.json');assert a['passed'] and ae['exit_code']==0
        audit=f"""预冻结独立审计真实PASS/Popen.wait EXIT0：worker{a['PID']}/UID{a['UID']}/ticks{a['startticks']}，{a['checks']:,}检查，最大数值差{a['maximum_numeric_difference']:.9g}。覆盖全部255原始record矩、120个实际TRAIN权重/norm/响应统计、696正规方程、373,572 inner标量选点、18规则全部20,754段/882人及汇总。另仅按预定四record、轮换seed，从原EEG手动原层路径重建T6encoder调用/384原生输入窗、W4调用/16,880输入点，1,474,560个特征值最大差{a['maximum_NN_feature_difference']:.9g}。科学段{a['wall_seconds']:.6f}秒/CPU{a['CPU_seconds']:.6f}秒、外层真实wait{ae['wall_seconds']:.6f}秒、峰RSS{a['peak_RSS_bytes']:,}B。0重新拟合/0optimizer；**该独立审计有上述有限NN，不是0NN，也不是全量EEG/全部inner预测重算**。原[完成回执](coordinator_audit_v01/COMPLETED.json)和[真实退出](coordinator_audit_v01/EXIT.json)保留，图文终验由协调另记。"""
    body=f'''# D38：固定强T/W内部表征的联合读出没有带来相关增量

唯一正式矩阵已完整结束并真实退出0：原85 CAL/49人/四family、三seed，120分解/696实际系数向量、18规则全部完成。固定C三seed均r **{lookup['C']['r']:.9f}**；联合TW96为 **{lookup['TW']['r']:.9f}**，差 **{lookup['TW']['r']-lookup['C']['r']:+.9f}**。三个seed均下降，且联合不胜仅两物理输出的P控制或W32；没有通过内部表征增量的性能门。本轮是HELD CAL条件探索，不是新VAL性能、未知人员确认或SOTA。

全部单支、输出控制、截距和负效应完整保留，不以个别人/某seed相对较弱T单支的微升替代主结论。正式没有更新专家或使用optimizer，没有打开旧VAL/test/IS/外部。完成技术计算不等于科研目标完成；目标仍ACTIVE。

## 1. 问题、固定对象与时间坐标

D30跨T/W固定融合曾显示实际互补，输出门控和D37 raw短lead残差则未稳定改善。本轮只问：原固定强C之外，已学习的内部非线性时间特征是否能支持超出普通输出再加权的共享线性增量？它不是认定内部特征一定更好，也不把线性探针本身当创新。

使用D33 fold0 HELD个人T/W：原426记录框架按fold0排除12个held来源后，实际共享训练为282记录/25family；49人个人TRAIN合计220记录，个人专家由同fold起点固定末轮训练。本85条CAL/四family未用于这些专家的直接拟合。这里仍有此前架构/预算开发暴露，不能称校准集在整个研究流程盲法。source-family与人员混杂，四family不是四个独立随机群体。

T从`encoder.output`64→8投影前捕获[B,192,64]token，保留原192窗/hop96/global64完整位置和padding batch。每通道以原对称Hann和同一分母FP64累加到物理时间；W捕获`final_conv[2]`前32维GELU，按原CORE4096/halo124裁切。原T投影、head、Ccap、正仿射和W最后标量层都继续运行；C始终是(T+W)/2，**没有用新特征替换Ccap**。T的点特征拼接不等于原flatten全窗/平方/Ccap可交换，也不保证64维比原1536维全窗latent包含更多信息。

T仍可访问原native窗范围，Hann正支持下最大±190；W仍±124。本轮未添加lag/history，不称在线因果或新历史机制。原85条共4,595,952点、Hann有效4,591,702点；沿D36/D37首有效点1取完整3,840点不重叠段，1,153段/4,427,520点，未新裁头或改mask。

所有模块eval/no_grad、hook只旁路读取并及时移除。正式一次255T+255W模型记录提取同时输出原物理预测；255条T/W/C旧缓存逐点核验最大差全部**0**、mask完全一致，固定atol/rtol1e−12未改。因此以下差异不能解释为悄改了原C或时间拼接。

## 2. 四角色与严格TRAIN选择

每个seed都预测物理残差y−C_s并部署C_s+修正：P仅用原物理[T_s,W_s]两列，T用64维token，W用32维GELU，TW拼96维。P相当于普通T/W再加权、尺度及偏差校正，防止把它误作内部表示收益。另保留不修正C与只加TRAIN残差均值，共18规则。三个表征角色从同份RAM特征逐段取列/子矩复用，P复用同次标量，没有为每角色多做EEG forward。

采用共享head，非147个个人head；留book1/2时分别15/5名评估人无probe TRAIN记录，仍以同一共享映射覆盖全49。同一人的各family用同一冻结checkpoint；不同个人潜坐标语义没有证明一致，共同初始化或相同维度不是对齐证据。共享读出仅是确定的checkpoint条件函数，不宣称未知人员泛化。

每实际TRAIN每seed/role重算列均值、标准差、常量列和残差响应均值，截距不惩罚；人员权重1/(TRAIN人数×该人在TRAIN的目标点数)。不使用全人CAL中心化或旧特征norm。98列[T64,W32,Tphysical,Wphysical]原始record充分矩在正式同次XTX中生成，再取role子矩；没有另做全特征统计遍历。

四outer各留一family；12逻辑inner划分只六种唯一两family TRAIN集合。每组×三seed×四role=72实际分解，各九λ，共648向量。每outer每role按三seed等权的inner物理人宏r共同选一个λ；严格r相同才低MSE/较大λ，无epsilon。四role分别选λ，不是四role共一个λ，也不是seed各自选。全部16选择先冻结后，outer仅按所选λ解48向量/48分解，共120/696；无outer全λ表。

λ固定10^-6…100九值。评分为段内物理PCC/MSE，先人内段平均再人宏；真常量预测/目标r0并单列，NaN/Inf失败，不把它们改成0。未知mask点和未入原完整段的尾不混入分数。下列留family敏感性只重聚合已有OOF标量，不参与选择、训练或新预测。

## 3. 图1与全部18规则

![图1：主结果](results/report_v01/01_OUTER_MAIN.png)

图1左右分别是49人宏r、MSE，六组柱为等seed均值，黑点是三个seed；所有学习输出是C加对应修正，不能把图中“T64/W32”读成重新训练的单模型标量。C与截距r相同；P的MSE最低，但其r也低于C。TW比T/W单支均MSE低，却在相关上低于C、P、W，且只在seed1024比T微高，其余两seed更低。

{table(roles,[('label','角色'),('r','等seed均r'),('MSE','等seed均MSE')])}

以联合TW为左项的完整均值差：

{table(contrasts,[('reference','参照'),('delta_r','TW−参照 Δr'),('delta_MSE','TW−参照 ΔMSE')])}

MSE对应幅度/偏差与波形误差，不能代替PCC。即使联合MSE优于C和截距，也没有超过P；本轮不以DC/幅度校正宣布核心解码性能达标。

{table(rows('RULES'),[('rule','规则'),('people','人'),('r','r'),('MSE','MSE')])}

## 4. 图2：全49人配对

![图2：逐人配对](results/report_v01/02_PAIRED_PEOPLE.png)

图2四panel是TW相对C、P、T、W的同人宏r差，横轴固定49人顺序，颜色为同三seed，零线是无增量。TW−C三seed正差仅6/3/1人，负差43/46/48人，中位差均负；TW−P也仅8/8/9人正、41/41/40人负。相对较弱T存在个别人阳性和seed1024极小均值阳性，但不足以推翻主控制。图中147点共享人员、目标与上游专家，不能当147独立样本；没有独立显著性检验或筛人后再算成功率。

{table(pair,[('seed','seed'),('reference','参照'),('positive','正差人'),('negative','负差人'),('mean_delta_r','均Δr'),('median_delta_r','中位Δr'),('minimum','最小'),('maximum','最大')])}

含截距控制的完整15条seed配对（及735个人配对原CSV）如下：

{table(rows('PAIR_SEEDS'),[('seed','seed'),('left','左'),('right','右'),('people','人'),('delta_r','Δr'),('delta_MSE','ΔMSE')])}

## 5. 图3：来源异质性与留一重聚合

![图3：family配对](results/report_v01/03_FAMILY_EFFECTS.png)

四panel对应TW减C/P/T/W，四组按book1/10/12/2贡献44/4/7/23人，人员跨来源重叠。TW−C、TW−P和TW−W的四family×三seed相关差均为负；相对T在book1/2个别seed有很小正差，book10/12仍负。book10仅4人，不能把最深柱视为有精确独立统计功效的机制证据。下面完整60个family配对保留截距/MSE；不挑正差故事支持联合机制。

{table(rows('PAIR_FAMILY'),[('seed','seed'),('right','参照'),('family','family'),('people','贡献人'),('delta_r','TW−参照 Δr'),('delta_MSE','ΔMSE')])}

删除某family后，重新对每人的剩余段平均，再对有剩余段的人平均；留book1/2后只有34/44人，其他留出保留49。它是描述性敏感性，不能当始终相同49人的因果对照或48次独立验证；不据其选λ。

{table(lofo,[('dropped_family','删除family'),('seed','seed'),('reference','参照'),('people','剩余人'),('delta_r','Δr')])}

## 6. 图4：内层选择未支持进一步扩大网格

![图4：内层曲线](results/report_v01/04_INNER_SELECTION.png)

四面为各outer的inner等seed物理r，横轴log λ、纵轴r，P/T/W/TW四线与星标全部展示，各panel纵轴不同。所有T/W/TW角色都选100，即原网格最强收缩；P在book1/2选.1，在book10/12选100。内层偏好更强收缩而外层仍未胜C，不能据此自动扩λ、改特征/归一化、改个人head或打开开发VAL追分。强收缩可能压低校正风险，但不能把边界趋势当新实验已经成功。

{table(choices,[('family','outer family'),('role','role'),('alpha','λ'),('r','inner等seed r'),('MSE','inner MSE')])}

全部432个seed候选、144个共享候选、19,008 inner人行和373,572 inner段行均保留原表。内层星标是选点证据，不是外层泛化确认；三seed共享λ也不是同参数或三份独立数据。

## 7. 图5：名义维度与有效df不是同一概念

![图5：容量（V02）](results/figure_layout_v02/05_EFFECTIVE_CAPACITY_V02.png)

图5V02左为非截距维度2/64/32/96，右为每role十二个outer fit的ridge有效df，均不含不惩罚截距。原V01把两种量共用0…100纵轴，实际df<1.6被压扁，现仅分panel显示，原图/原数值保留、0新NN/拟合。T/W/TW都选λ100，实际df分别约.56–.58/.304–.307/.859–.867；P可在.0197与1.56附近，反映选择λ不同。df来自同次eigh的sum(e/(e+λ))，不是新增拟合，也不是网络表示维度或严格相同容量的证明。

{table([dict(role=role,**v) for role,v in df.items()],[('role','role'),('minimum','最小df'),('maximum','最大df'),('fits','outer fit')])}

96维联合有更大参数空间，标准化/同λ/嵌套验证并不消除容量混杂；即使它阳性也不能只凭拼接称创新。本轮实际未过P、W或C，更没有取得机制归因前提。个人坐标不对齐、MSE拟合目标与PCC验收差异、点Hann压缩相对原Ccap全窗的信息变化，都只是限制或候选解释，未被本轮设计单独因果验证；不把它们写成已找到失败原因。

## 8. 实际计算、保存、工程与继承成本

正式wall **{done['wall_seconds']:.6f}秒**、CPU **{done['CPU_seconds']:.6f}秒**、峰RSS **{done['RSS_peak']:,}B**、CUDA reserved峰 **{done['CUDA_peak_reserved']:,}B**；真实父wait **{ex['wall_seconds']:.6f}秒**。其中一次提取wall {extraction['wall_seconds']:.6f}秒/CPU{extraction['CPU_seconds']:.6f}秒。CPU可超过wall；它不是纯GPU kernel耗时，不能与旧训练optimizer更新作等量算力比较。

原NN预算精确完成255T+255W记录：T2478 calls/158592输入192窗/143241保留窗，W3480calls/14587656输入点时刻。**85个EEG文件和85个HELD wave/mask读取；目标仅为这85份既有wave缓存的y列，没有另读85个envelope文件、重新处理或拟合尺度。** 旧prediction_expected里的target_reads=85是逻辑目标记录数，不能误报为本轮85次额外原目标文件打开。

{table([dict(key=k,value=v) for k,v in done['counts'].items()],[('key','实际工作项'),('value','值')])}

三seed原段FP64 feature 10,201,006,080B只驻RAM，没有存全量feature/native token。255份原始98列充分矩{extraction['record_moments_bytes']:,}B和12份预定首段/三seed feature与原标量{extraction['audit_feature_bytes']:,}B仅2203保存，都是正式同次计算结果，没有为审计再XTX或NN。12列OOF净425,041,920B、所有TRAIN统计/系数/截距也只在2203。root正式结束前{done['root_bytes_before_receipt']:,}B，低于1GiB；32GiB RSS/8GiB GPU/2h/SATA保留64GiB均为保护上界非ETA，未删除旧资产。

工程独立记账：V01仅冻结，0NN。V02在纯synthetic的逐点参考dtype检查处真实EXIT1，专家/EEG前0真实调用；保留原源/失败。正式FP64累加未改，只修参考向量显式FP64、原2e−12门不变。V03唯一四个无梯度整专家调用（2T+2W）逐位plain/hook一致，另T64→8和W32→1小层各一次；1EEG/0目标/0optimizer/0性能。工程wall1.064382秒/CPU1.186480秒，父wait3.077563秒/RSS1,388,331,008B/CUDA236,978,176B。36个纯mock加权增广LS参考另列，非36次真实拟合；原6.3GB身份hash准入也不冒称已包含在正式worker计时。

继承D33 helper297专家16,936,359更新/277.141118 worker小时，以及D24 fold0共享T2,026,682更新/6742.5372秒；本轮不重训专家不等于零继承成本。不复用D33小gate、IS或FULL专家部署，不把其全部预算机械计入；原缓存生成、预处理、统计/Ccap尚有继承成本，未重新测量的部分不声称精确总量。

正式完整轻量39文件ZIP10,358,082B、SHA7b1ec48d…已本地逐文件大小/SHA和CRC通过；完整日志在ZIP和解包目录，5张canonical图实际查看（图5V02）。Windows只保留源/配置/身份与结构化标量/静态图/图文，未回传充分矩NPZ、OOF NPY、feature、权重、norm或系数。

## 9. 独立审计与最终判定

{audit}

原正式协议SHA e509e73a…、原源、工程失败和退出均保持。生产自检包含所有source/stamp、294已实际SHA核验的原权重身份复用、完整有限特征、原T/W/C逐点差0、共同mask、TRAIN人员点权重、全部120/696和表行数、正规方程、截距PCC不变与真实退出。图文/白名单检查不代替独立数值审计。

本轮技术完成，当前内部表示联合增量候选**NO_GO**：未超过原C、普通输出控制或W单支，不能追加最终CAL head、打开helper/FULL VAL、扩大λ/历史或神经模型追分。阴性仅限当前固定专家、共享坐标、特征lift、MSE-ridge与选择/权重/支持条件，不证明全部内部信息无效，也不自动授权“改成非线性必成”。FULL坐标桥本来就未成立，本轮没有移植任何系数。

完整18规则、15seed/735人/60family配对、48留family及16选择点在主文或原CSV保留；未展开的373,572 inner段/全部19,008 inner人/72规则family表仍完整在results。当前只是已见人员、四audiobook来源、重复开发CAL的有限探索，不作外部或临床结论。主目标性能超过强C/K、形成方法学证据仍未完成，协调已另行明确D39只读既有缓存的等权多seed平均诊断，待本轮归档后按其独立范围执行；本报告尚无D39新读数，不因技术或归档成功结束goal。
'''
    (ROOT/'REPORT.md').write_text(body,encoding='utf-8',newline='\n');print(json.dumps(dict(chars=len(body),TW_minus_C=contrasts[0]['delta_r']),ensure_ascii=False))
if __name__=='__main__':run()
