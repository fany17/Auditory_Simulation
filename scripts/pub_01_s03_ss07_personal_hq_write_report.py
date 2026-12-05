"""Assemble Chinese D35 prose and complete scalar appendices; no array analysis."""
import csv
import json
from pathlib import Path

WORK=Path('E:/BCI_LFP_EEG/Project/0_EEG_Explanation_Auditory/_worktrees/Auditory_Simulation_ss06')
DATA=WORK/'reports/pub_01/s03/incremental_continuity/personal_hq_control/run01'
def table(name):
    with (DATA/'results/report_v01'/name).open() as f:return list(csv.DictReader(f))
def md(rows,columns):
    out=['| '+' | '.join(label for label,key,fmt in columns)+' |','|'+'|'.join('---' for _ in columns)+'|']
    for row in rows:
        out.append('| '+' | '.join(format(float(row[key]),fmt) if fmt else str(row[key]) for label,key,fmt in columns)+' |')
    return '\n'.join(out)


def run():
    summary=json.loads((DATA/'results/SUMMARY.json').read_text())
    diag=json.loads((DATA/'results/scalar_diagnostics_v01/COMPLETED.json').read_text())
    assert summary['completed']==147 and summary['updates']==5864581 and diag['fallback_minus1']==80
    body='''# D35：个人 HQ 适配改善有限，仍未超过强单专家与固定融合

2026-12-03 · PUB-01-S03_SS07 · 147 项全部完成、真实退出0；独立保存状态与缓存复核 **PASS_WITH_LIMITATIONS**。性能/SOTA与方法创新目标未达，SS07/goal保持ACTIVE。

**个人 HQ 的三seed平均 r=0.188496636、物理MSE=0.236637701。相对共享 HQ 的 r 提高0.007397312，但低于个人 Transformer 0.214140595、个人 Sea-Wave 0.216585948、固定融合 C 0.231533661及 D33 K 0.231595782。** 80/147项选中起点−1；其余67项只选第0或第1轮。全部147项的后续在线TRAIN目标降低，却有146项末轮VAL r低于起点。当前证据支持“此固定适配规则的可保留收益有限且后续漂移明显”，不证明某个单一过拟合机制，更不支持继续增加轮次或小网格追分。

## 评价对象与完整执行

原三seed1024/2026/31415 × 同49人=147项。原305个人TRAIN记录、对应49条VAL；每个人只访问自己的TRAIN与VAL，初始化来自D34对应选定共享HQ（1000/960/960轮）。11,094,273参数全部参与微调，71维原ID条件器、8层/2头与dropout保持；不新增adapter、teacher、forecaster、融合或个人尺度。全部记录来源和访问明细在每项COMPLETED中，完整[轻量结果](LIGHT_RESULTS_V01.zip)保留真实退出、−1、逐轮、选点、逐块与成本。

主分数沿用原49人、752个约60秒块、2,887,631个有效点：人内平均块指标，再49人等权，最后三seed等权。r越高越好，MSE越低越好；MSE在原包络尺度，以冻结D34 TRAIN norm和对应seed全局正仿射a/b输出，不拟合个人或VAL尺度。三个seed不是三个独立刺激集。C是两种个人专家固定0.5混合，D33 K是已开发的常数融合；同评分支持不等于等训练量、等时间权限或独立比较。

| 方法 | 平均r | 平均物理MSE |
|---|---:|---:|
| HQ个人 | 0.188496636 | 0.236637701 |
| HQ共享起点 | 0.181099324 | 0.242290799 |
| Transformer个人 | 0.214140595 | 0.243423110 |
| Sea-Wave个人 | 0.216585948 | 0.238145332 |
| 固定融合C | 0.231533661 | 0.235785952 |
| D33 K | 0.231595782 | 0.235745237 |

完整汇总为18条seed规则/882个人行；本轮新HQ选中结果2256块、809条逐epoch轨迹、147份成本。不是从最好seed、人物或故事挑主表；全部seed表和配对差列于附表。

## 图1：适配未弥合强基线差距

![图1 主性能](results/report_v01/01_MAIN_PERFORMANCE.png)

**图1。** 左为49人宏平均r，右为同支持物理MSE；各柱为三seed均值，黑点完整保留三个seed。个人HQ比共享HQ的r三个seed均提高，但三个seed都低于T/W/C/K，差距并非一个不利seed造成。MSE上个人HQ均值低于T和W，却略高于C/K；其中相对W/C/K仅1024方向有利，另两seed不利，因此不能只报告均MSE“接近”便判断已达强模型。这里没有独立测试或SOTA排名，C/K的单双专家与继承成本须另看账本。

## 图2：双指标、种子与人员权重必须一起看

个人HQ−共享HQ：三seed Δr=+0.006656043/+0.007332493/+0.008203400，均值+0.007397312；ΔMSE均值−0.005653097。三seed先在人内取平均后，r为31正/18相同/0负；MSE为18改善/13变差/18相同。**非负r受到“严格选点且允许−1”规则保证**，31正不能直接当无选择偏差的泛化成功。

个人HQ−T的平均Δr=−0.025643959，49人仅5正/44负；对W为−0.028089313，6正/43负；对C为−0.043037025，3正/46负；对K为−0.043099146，也是3正/46负。后三个对照的少数阳性人物不改变全矩阵结论，不据此挑人或建个人路由。

![图2 配对种子差](results/report_v01/02_PAIRED_SEED_DELTAS.png)

**图2。** 两panel为个人HQ减各参照的Δr与ΔMSE，零线与三个黑点同时显示方向。r除共享起点外全部为负；MSE对W/C/K出现一负两正，说明均值受种子与人员异质性影响。对W的平均MSE略低0.001507631，但人均只有14/49人改善、35人变差；去掉audiobook_13_2的6人后，ΔMSE变为+0.005518025899。均MSE优势不能概括为普遍误差降低，更不能抵消r的明确劣势。

人员聚类探索bootstrap先在每人内平均3seed，再对49人重采样10,000次，固定随机种子20261202。共享对照的Δr区间[0.004838789,0.010148180]、C对照[−0.050882536,−0.035310706]；共享ΔMSE区间[−0.013303009,0.001558030]跨0。区间描述当前开发集的人分布，未校正反复开发/选点、共享story和多重比较，不是独立确认性概率、不是三seed×49个独立实验。全10项区间和符号人数在附表。

## 图3：有效选点极早，继续训练普遍损失VAL相关度

| seed | 实际轮数分布 | 选中−1/0/1人数 | 正式更新 |
|---|---|---|---:|
| 1024 | 5轮28人、6轮19人、7轮2人 | 28/19/2 | 1,943,494 |
| 2026 | 5轮25人、6轮23人、7轮1人 | 25/23/1 | 1,955,095 |
| 31415 | 5轮27人、6轮18人、7轮4人 | 27/18/4 | 1,965,992 |

147项均按预定patience5自然停止，实际5–7轮，没有训练失败、恢复或事后缩预算。80项−1、60项第0轮、7项第1轮；−1是未更新起点，第0轮是已完成一整轮，不是“零训练”。全部被选模型前缀合计527,581次更新，实际为评估早停付出5,864,581次，成本不能只算选中前缀。

![图3 适配轨迹](results/report_v01/03_ADAPTATION_TRAJECTORIES.png)

**图3。** 三panel对应三个seed，横轴−1到最后真实执行轮，纵轴为各人VAL r减自己的−1值；浅线为49条真实轨迹，紫点为该人选中轮。曲线不补齐停止后不存在的评价，也不把不同存活人数的均值连成“总体学习曲线”。少数人在第0/1轮短暂升高，多数后续向下；末轮平均r为0.128359513/MSE0.315554784，146/147项末轮r低于起点，显示最终参数与可保留选点差距大。这个现象与参数漂移/过拟合假说相容，却未隔离loss、采样、学习率和共享预训练分布的因果作用。

保存的在线TRAIN目标首轮到末轮147/147降低，平均变化−0.122367796。该值是每batch有效点MSE与逐窗r组成的原目标，再按监督窗数加权的**变化参数轨迹**，不是固定最终权重在整个TRAIN上的重评分，也不是Adam实际更新方向；因此不把它当静态泛化gap的精确估计，不据此直接批准新loss/lambda或延长轮次。

## 图4、图5：人员和story异质性没有挽回主结论

![图4 人员异质性](results/report_v01/04_PERSON_HETEROGENEITY.png)

**图4。** 每点为一人的三seed平均r；左横轴共享HQ、右横轴C，纵轴均为个人HQ，虚线为相等线。左图31点略高、18点重合，正好对应起点回退保护下有限可保留增益；右图46/49点低于C，仅3点高，且高分人物仍可能落后较多。两panel轴范围不同，不能用离线的视觉距离代替精确Δr；没有标注的人物不能被事后挑选为新主评价组。

![图5 story敏感性](results/report_v01/05_STORY_SENSITIVITY.png)

**图5。** 行是五个VAL story，列是个人HQ减共享/T/W/C/K的人员加权三seed平均Δr；红正蓝负，共用对称色尺并保留格内数值。共享增益五story都正；个人HQ对W/C/K五story都负，对T仅podcast_15的4人略正0.002595032。对C最大负差来自audiobook_5_2的23人（−0.063851562），但去掉该组其余26人仍为−0.024624166；五种逐story留出都不能翻转负差。因此低于C并非仅由一本书导致。story和人员在此未交叉分配、每组4–23人不等，不能把格子解释为独立语义类别效应，也不能当未见story泛化实验。

MSE异质性与r不同。对共享HQ的story ΔMSE在两本书为正、三个podcast为负；对C只有audiobook_13_2为负，其余四组均为正。audiobook_13_2的6人对W的ΔMSE为−0.051858170，足以主导均MSE的微小改善。附表完整呈现全部25条story差和25条留一story描述，不借敏感性挑子集。

## 图6：实际成本、早停与继承链

![图6 实际成本与选择](results/report_v01/06_ACTUAL_COST_AND_SELECTION.png)

**图6。** 左panel每点是一个fit的真实更新数（千）和fit-body worker小时，三色对应seed；中图为真实完成轮数的人数，右图为−1到20的选中轮分布。实际执行只在5–7轮有质量，选中只在−1/0/1有质量，其余零计数来自完整上限坐标，不是未报告实验。左图大体随步数增加，个别较短时长还受队列收尾并发变化影响；worker小时不能直接当GPU独占时长，也不能从少数工程步推全队列ETA。图无显著性检验，全部147成本原表保留。

本轮正式5,864,581更新、809完整轮，消耗上限22,415,400的26.163%。训练46,913,121个512监督片段、24,019,517,952名义目标点/24,018,225,389有效目标呈现；15,963,468个320输入窗、5,108,309,760输入sample-times、5,864,581次前向、19,678次真实尾输入。VAL含147项必需−1和809轮评价共956个人评价；3,183次B64调用/178,399个320窗/57,087,680输入点。最终评分直接复用当次选点cache，没有额外专家推理。

fit-body累计 **72.914826 worker-h**、CPU67.012456h；原queue wall9.297203h；父真实Popen.wait累计73.109813h，与fit-body差701.953秒含启动、导入、轮询/退出回收等，不能全部叫GPU训练或暂停等待。各seed worker-h为24.247049/24.479151/24.188625。单worker实测峰GPU allocated551,150,592 B/reserved807,403,520 B，RSS2,188,570,624 B，均在冻结3GiB/4GiB内；无重演外层暂停或时限改写。

继承D34三套共享HQ18,000更新/1.302352 worker-h，包含原完整1000轮随机crop训练、固定norm与三次合法TRAIN仿射来源。HQ谱系至少 **5,882,581更新/74.217178 worker-h**，不把DECAF训练计为本轮初始化成本；工程4次丢弃更新另列，D34工程/作者源码核验、CPU后处理、规范化统计和过去所有SS07探索也不伪装计入该fit-body小计。选点评价已经包含在fit-body和相应推理计数中，不重复加一次。与D29个人T的9,240,069更新/约123.609h、D27个人W147项约78.583h以及它们的共享上游/校准/预训练不同；C是双专家、完整继承链约44,841,995异阶段更新/267.168h，不能把不同大小前向的“每更新”或“每epoch”等同算力。D33 K另有helper/OOF与小门成本，r微升不代表廉价无继承。

服务器保留147份CURRENT合计19,605,585,643 B、SELECTED模型6,529,780,425 B、选中cache70,250,838 B。根32GiB/储备64GiB及原子写暂存规则未放宽；未删除旧资料。所有这些状态和预测始终留2203，本地只有路径/大小/选中SHA。轻量ZIP2,542,495 B，2461成员/2460原文件，CRC与每文件大小/SHA全部通过，无PT/NPY/NPZ/norm/a,b。

## 图7：保持原生部署坐标，而非把拼接收益归为适配

![图7 原生到物理监督几何V02](results/figure_geometry_v02/07_NATIVE_PHYSICAL_GEOMETRY_V02.png)

**图7。** 这是明确标注的几何示意，不是EEG波形或性能证据。上panel显示512目标片段如何覆盖固定全局320原生瓦片，同B8去重后一次前向，网络仍看到各完整320输入；这里“无Hann”特指不做预测Hann混合，原监督Hann正支持mask保留。下panel的V02采用合成N=1121：完整前缀[0,960)、真实尾EEG输入[801,1121)，监督正支持[1,1055)，因此仅接[960,1055)的95个有效尾目标，[1055,1121)灰色斜纹部分不监督；完整前缀不被覆盖。本轮工程max5输入与跨record/尾批已实际验证，若简单丢尾每pass会少7632监督窗中的694553个有效呈现，故不能那样静默改预算。

原图V01保留于report_v01，它以N=1001画名义960:1001后缀，而此时监督支持止于959（exclusive），名义尾没有合法目标，原图容易被误读成实际有效补尾。V02仅修这一合成示意和标题，不改科学源、真实坐标、评分、其余六图或任何NN；[订正回执](results/figure_geometry_v02/COMPLETED.json)明确0数据/NN/优化。

VAL的原752整块全位于完整320前缀，147项必需−1评价同时与D34原输出和original_BLOCKS比较，**全部预测/块r/MSE最大差0**；没有额外全共享VAL pilot，没有换Hann再把改善全归个人FT。网络有离线双向上下文：320点内未来权限最大319点（约4.984秒），不是在线因果；T约±190、W约±124的原权限不同，同评分支持不等于同延迟。真实尾取自同一record，不跨人或跨记录，不使用历史真目标作为额外输入。

## 优化、来源与独立核验边界

固定原305 TRAIN、记录原序、512/hop6/B8含尾批；原D29目标0.8有效点总体MSE−0.2逐窗r、分母sqrt(SSp×SSy)下限1e−5。AdamW基准lr1e−5/WD.01；原作者cosine重启10/t_mult1.2/min_lr1e−7，每epoch先step、每optimizer.step后batch_step，并按eta×sqrt(B/(epoch_size×period))改变实际WD。21轮/pat5/严格r改善和−1回退预先冻结。fresh-start-only，无resume或自动重试；原真实四步工程只验证形状、可微坐标、梯度和原子保存/加载值，不冒称下一步恢复等价。

D34共享训练使用作者负Pearson+.2L1与随机320crop；D35改用既定个人适配监督/目标/优化规则。因此“共享→个人”是整套个人适配政策的增量，不是只改变人员标签的单因素因果估计。D35对T/W补齐了同49人个人数据和512监督控制，架构、初始化、目标尺度桥及时间权限仍不同。本轮也未完整复现作者原挑战split/hidden test/ensemble，不能以当前阴性否定原HQ论文。

唯一正式根为`/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_hq_control_20261202`；input_v02/PROTOCOL_V01 SHA `55440da976644bd267d653e3b5a0e2efa66bbd66aaae66707705a79b735890e3`，26源/小资产与530既有stamp，包含三seed真实original_BLOCKS、D29 INPUTS及mask、D34固定norm/a,b和选中权重/cache身份。原科学源/工程原件保留，未重哈希原EEG大文件。代码2ebcd15、启动和完成门控report e2ceef0；REPORT_SOURCE_V01 SHA31951e0d…实际Popen.wait0/2.568542秒，0数组/状态解码/NN/优化。后续轨迹诊断源3a39f267…只读已存标量，0.030912秒/0NN，未做新实验。

官方HQ固定commit cad9ddc55953a6e5d33609fa63136e65e9f9b853的规格溯源及D34原差异见[完整D34](../../hq_decaf_interfaces/run01/REPORT.md)。无明确原代码再发布许可的作者文本仍仅留2203，本地只保留自写实现和来源索引，不vendor作者源码。所有计算和数据/权重/缓存留2203，原test/外部、患者和其他支线未打开，无新下载/新fit/新尺度或PR合并。

协调独立审计实际覆盖147份保存状态、2256块/309198检查、全部逐轮选择、终态Adam/调度/成本及原目标与选中cache的独立评分；选中和初始r/MSE最大差均3.885780586e−16，调度/计时差0，真实Popen.wait EXIT0。科学段49.6972秒/CPU70.5398秒，外层51.1173秒，RSS918,556,672 B。**范围不包括EEG→专家NN重放、未选中每个中间权重的完整预测或重新拟合TRAIN仿射**，0专家NN/优化/新校准。实际审计和科学结论见[协调审阅](COORDINATOR_RESULT_REVIEW.md)及其原回执，不把字节核验、标量汇总或独立cache评分混称三次原始数据重放。

## 综合判断与下一边界

本轮补全了公平评估个人HQ所缺的一步：几何未变、起点精确复现、完整参数和预定个人预算真实执行，技术和数值结果可信。它提高已开发VAL上的可选r，但仍明显落后强单专家和C，且多数人后续轨迹下降，不能据个别人、较好MSE或短暂峰值称SOTA/连续机制/ICML创新。

当前不批准自动延长HQ轮次、调小学习率/WD网格、按人挑模型或普通融合追小数点。下一步只给[证据约束提案](NEXT_SCOPE.md)，由协调根据全矩阵另定。重复开发VAL、5story与人员混杂、100个共享选点及个人选点累积暴露仍存在；独立泛化和性能目标未完成，不能用本轮归档关闭持续研究goal。

## 附表：完整18条seed结果

'''
    body+=md(table('RULES.csv'),[('方法','method',''),('seed','seed',''),('人数','people',''),('r','r','.9f'),('物理MSE','MSE','.9f')])
    body+='\n\n## 附表：全部15条配对seed差（个人HQ减参照）\n\n'
    body+=md(table('PAIR_DELTAS.csv'),[('参照','right',''),('seed','seed',''),('Δr','delta_r','+.9f'),('ΔMSE','delta_MSE','+.9f')])
    body+='\n\n## 附表：全部story差（个人HQ减参照）\n\n'
    body+=md(table('STORY_DELTAS.csv'),[('参照','right',''),('story','story',''),('人数','people',''),('Δr','delta_r','+.9f'),('ΔMSE','delta_MSE','+.9f')])
    body+='\n\n## 附表：逐story留出描述（不是新留组训练或确认测试）\n\n'
    body+=md(table('LEAVE_ONE_STORY_OUT.csv'),[('参照','right',''),('移除story','removed_story',''),('余人数','people',''),('Δr','delta_r','+.9f'),('ΔMSE','delta_MSE','+.9f')])
    body+='\n\n## 附表：探索性人员bootstrap（非确认性统计）\n\n'
    body+=md(table('PERSON_BOOTSTRAP_EXPLORATORY.csv'),[('参照','right',''),('指标','metric',''),('均差','mean','+.9f'),('2.5%','CI_low','+.9f'),('97.5%','CI_high','+.9f'),('正人数','positive_people',''),('负人数','negative_people',''),('零人数','zero_people','')])
    body+='\n\n## 附表：全部147项个人结果、选点和实际成本\n\nr/MSE为该人块宏平均；wall为fit-body秒，包含相应验证/保存。全部逐块、逐epoch和更完整的内存/推理计数保留在[原CSV](results/report_v01/COSTS.csv)、[809轮表](results/report_v01/EPOCHS.csv)与[147原始记录](results/fits/)，不把以下摘要替代原证据。\n\n'
    people={(r['seed'],r['subject']):r for r in table('PEOPLE.csv') if r['method']=='HQ_PERSONAL'}
    rows=[]
    for row in table('COSTS.csv'):
        person=people[row['seed'],row['subject']];rows.append(dict(row,r=person['r'],MSE=person['MSE']))
    body+=md(rows,[('seed','seed',''),('人','subject',''),('r','r','.9f'),('MSE','MSE','.9f'),('实训轮','epochs',''),('选中轮','selected_epoch',''),('更新','updates',''),('wall秒','worker_wall_seconds','.3f')])+'\n'
    (DATA/'REPORT.md').write_text(body,encoding='utf-8')


if __name__=='__main__':run()
