"""D39 Chinese report from scalar evidence; never opens waveform arrays locally."""
import csv
import json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE/'reports/pub_01/s03/incremental_continuity/fixed_multiseed_waveform/run01';DATA=ROOT/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def fmt(value):return f'{value:.9f}' if isinstance(value,float) else str(value)
def table(data,columns):return '\n'.join(['| '+' | '.join(label for key,label in columns)+' |','| '+' | '.join('---' for key,label in columns)+' |']+['| '+' | '.join(fmt(row.get(key,'')) for key,label in columns)+' |' for row in data])
def run():
    done=read(DATA/'COMPLETED.json');ex=read(DATA/'EXIT.json');assert done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait']
    allrules=rows('RULES');lookup={(r['support'],r['rule']):r for r in allrules};references=rows('ORIGINAL_SCORE_MEAN_REFERENCE');summaries=[]
    for support in ['CAL','FULL']:
        new=lookup[support,'C6'];old=next(r for r in references if r['support']==support)
        summaries.append(dict(support=support,C6_r=float(new['r']),C_mean_r=float(old['r']),delta_r=float(new['r'])-float(old['r']),C6_MSE=float(new['MSE']),C_mean_MSE=float(old['MSE']),delta_MSE=float(new['MSE'])-float(old['MSE'])))
    K_r=sum(v['r'] for v in done['published_K_reference'])/3;K_mse=sum(v['MSE'] for v in done['published_K_reference'])/3
    paired=rows('PAIR_SUMMARY');lofo=rows('LOFO_PAIRS');c6lofo=[r for r in lofo if r['left']=='C6'];missing=read(DATA/'LOFO_MISSING_PEOPLE.json')
    audit='独立审计尚未在本地取得原回执，不提前写PASS。'
    path=ROOT/'coordinator_audit_v01/COMPLETED.json'
    if path.exists():
        a=read(path);ae=read(path.parent/'EXIT.json');assert a['passed'] and ae['exit_code']==0 and ae['true_Popen_wait']
        audit=f"""独立预冻结缓存全评分审计真实PASS/Popen.EXIT0：177,769检查、最大差{a['max_abs']:.9g}，固定atol2e−12/rtol2e−11未改。覆盖268缓存、全部11,430块/588人、5,715旧C和完整十张标量表/所有LOFO缺人表；0NN、0fit、0optimizer。科学段{a['wall_seconds']:.6f}秒/CPU{a['CPU_seconds']:.6f}秒、父wait{ae['wall_seconds']:.6f}秒/RSS{a['RSS_peak']:,}B。它从既有波形重新计算固定组合及评分，**不代表原EEG→专家NN独立重放**。原[完成回执](coordinator_audit_v01/COMPLETED.json)/[真实EXIT](coordinator_audit_v01/EXIT.json)保留；全文/三图终验由协调另记。"""
    body=f'''# D39：固定六专家波形平均取得内部性能增益

本轮原唯一计算已真实退出0，三项新增固定公式全部完成。指定FULL旧验证缓存上，C6人宏r **{summaries[1]['C6_r']:.9f}**，高于原三个C分数均值 **{summaries[1]['C_mean_r']:.9f}**，绝对差 **{summaries[1]['delta_r']:+.9f}**；HELD CAL上C6 **{summaries[0]['C6_r']:.9f}**，原C分数均值 **{summaries[0]['C_mean_r']:.9f}**，差 **{summaries[0]['delta_r']:+.9f}**。两支持的C6都高于各自三个原C及T3/W3的r，保留为当前内部性能候选。

这是一个**六专家系统**，每个原C仅两专家，推理负担不同；C6不是三seed复现，分数均值也不是其预测。两份数据都已开发暴露，FULL权重曾在该VAL选点，本轮未生成独立测试成绩。普通ensemble不是连续性机制、新方法或独立SOTA；性能改善与科研新意/外部泛化分别判断，goal仍ACTIVE。

## 1. 唯一公式与原始支持

固定seed1024/2026/31415。每合法物理点只计算T3=(T1024+T2026+T31415)/3，W3=(W1024+W2026+W31415)/3，C6=(三T+三W)/6；同时复算原C_s=(T_s+W_s)/2。没有按人、组、块或结果改权重、筛seed、重新校准或训练。C6在数学上也等于三C波形先平均，但其PCC并不等于三个PCC的均值。

HELD CAL使用D33原85记录/49人/四family，原1,153×3,840完整段、4,427,520点；FULL使用D30原49记录/49人/五story、752块、2,887,631个原positive-Hann有效点。两个支持人员相同但记录、来源、上游专家不同，**分别汇总、从未拼接**。CAL是helper坐标，FULL是原全部TRAIN专家坐标，未移植D38系数或混用模型。

本轮仅针对固定公式明确开放既有FULL旧VAL缓存。原EEG、envelope目标数组、IS、test、DTU/ds004408信号或外部数据均未读取；目标仅来自既有七列波形cache第7列。所有旧波形与mask先核原SHA/stamp和列次序，不复制波形、不保存额外预测数组。

全部5,715个原C块先通过abs/rel1e−12身份门并保存ORIGINAL_C_BRIDGE，才统一计算三项新规则。最大r差1.38778e−15、MSE差1.94289e−15，原mask和每块有效点数完全保留。非有限值失败，真正常量r0加诊断；先对每块正mask取值计算PCC/MSE，再人内段平均，再49人等权。没有把所有采样点拼长后算一个r或按长记录加权人员。

纯合成证明该差异：两个相反噪声预测先平均波形r≈1，而两个r平均仅.411795150435；C6与三C波形均值最大差1.11e−16。mask/不齐块、人宏和常量/非finite反例通过，0真实缓存pilot。

## 2. 图1与全部六规则×两支持

![图1：两支持主结果](results/figure_layout_v02/01_TWO_SUPPORT_MAIN_V02.png)

图1上/下分别CAL/FULL，左r右MSE，六柱对应原三C、T3/W3/C6；灰虚线是原C**分数均值**，FULL紫点线是旧D33 K分数均值，不是新K预测或K6。C6相关柱在两支持均最高，单架构T3/W3均未超过任一原跨架构C，收益不能简化为“任意三个seed平均必胜双专家”。图1V01 CAL图例遮柱顶，仅图例移至空白下方产V02；原图/数值保留，0新评分。

{table(summaries,[('support','支持'),('C6_r','C6 r'),('C_mean_r','原C分数均r'),('delta_r','差r'),('C6_MSE','C6 MSE'),('C_mean_MSE','原C均MSE'),('delta_MSE','差MSE')])}

完整12个规则：

{table(allrules,[('support','支持'),('rule','规则'),('people','人'),('r','r'),('MSE','MSE')])}

FULL旧K已发布三seed均r {K_r:.9f}/MSE {K_mse:.9f}；C6相对该均r差{summaries[1]['C6_r']-K_r:+.9f}，仅作既有参考，不新打开K系数或逐人预测、不制造K6或声称新配对K显著性。C6的MSE没有全部胜出：CAL较C31415差.000648480098，FULL较C2026差.000805503373，部分旧K单seed也更低。保留这些不占优项，不将“r均改善”改写为所有指标/人员都改善。

## 3. 图2与全人配对

![图2：C6逐人差](results/report_v01/02_C6_PAIRED_PEOPLE.png)

图2两面按固定49人顺序展示C6减原三C的人宏r差，颜色是三个参照，不是C6的三次训练。CAL相对C1024/2026/31415分别48/47/46人正、1/2/3人负；FULL分别48/44/45人正、1/5/4人负。多数正向支持当前内部均值增益，仍不能称每个人改善或新独立样本。各点共享模型、人员和目标；未生成bootstrap显著性、seed标准误或筛人后结果。

下表包含所有22比较，不只C6有利项；1,078个人配对在原CSV完整保留：

{table(paired,[('support','支持'),('left','左系统'),('right','右系统'),('delta_r','Δr'),('delta_MSE','ΔMSE'),('positive_r','正差人'),('negative_r','负差人'),('zero_r','零差')])}

## 4. 图3、来源差异与完整留一组敏感性

![图3：组及留一组](results/figure_layout_v02/03_GROUP_AND_LOFO_V02.png)

图3上排是各family/story内先汇人后的C6−C_s r，下排是删除该组后从剩余块重新人宏；两列分别CAL/FULL，三个参照色全图一致。所有四CAL family、五FULL story对三个原C的r差均正；45条C6对C/T3/W3的留一组r差也均正，其中CAL最小.006133655、FULL最小.006694796。去book5_2后仍有正差，本轮增益不只靠该story；这不是用删组来挑最终系统。

图3V02仅把共用图例移到数据区域之外，原V01/数值保留。CAL存在同人跨family且人数不同；FULL的49人每人仅属一个story，按book13_2/book5_2/podcast15/21/30分别6/23/4/7/9人，属于人员与story混杂，不是同人跨story。图3总标题share people仅指CAL。删除组还可能失去整个人，不能把图柱视为独立实验，也不能平均组宏代替全体人宏。每个删除组的缺失人名单与剩余人数单列；LOFO中仍有10项C6配对MSE差为正，r稳正不意味着全指标占优。

全部54条组汇总：

{table(rows('GROUPS'),[('support','支持'),('rule','规则'),('group','组'),('people','贡献人'),('r','r'),('MSE','MSE')])}

完整45条C6留一组配对如下；其余54条T3/W3对C的LOFO比较及全部54个LOFO系统宏分，均在原CSV保留，不因阴性省略。

{table(c6lofo,[('support','支持'),('dropped_group','删除组'),('right','参照'),('people','剩余人'),('delta_r','Δr'),('delta_MSE','ΔMSE')])}

缺失人（空列表表示仍49人）：

{table([dict(support=r['support'],group=r['dropped_group'],people=r['people'],missing=', '.join(r['missing_subjects']) or '无') for r in missing],[('support','支持'),('group','删除组'),('people','剩余人'),('missing','缺失subject')])}

## 5. 系统成本、实际读取与退出

| 系统 | 每人专家数 | 解释 |
| --- | --- | --- |
| 单个C_s | 2（同seed T+W） | 三条原C是三个既有参照，非一个六专家预测 |
| T3 | 3 T | 额外同架构集成，不能称与C等算力 |
| W3 | 3 W | 同上，网络代价也不同于T |
| C6 | 3 T+3 W | 一个六专家系统，保留全部seed，不是三重复 |

本轮只读268原缓存，429,301,133B实际SHA核验、134 wave/134 mask/134缓存目标列，无EEG/原目标数组读取、0NN、0拟合/线性解/optimizer/权重搜索。旧mmap只读复用，全部C gate通过后才评分三新系统，不保存新预测缓存或训练参数。

正式worker3548635/UID1012/ticks152996745、supervisor3548634/ticks152996740，子进程NumPy导入前CPU0–3/GPU不可见，真实Popen.wait EXIT0/监督通过。wall{done['wall_seconds']:.6f}秒/CPU{done['CPU_seconds']:.6f}秒、父wait{ex['wall_seconds']:.6f}秒、峰RSS{done['RSS_peak']:,}B、根结束前{done['root_bytes_before_receipt']:,}B。保护上界4CPU/RSS2GiB/120秒/根64MiB，不是ETA或推理部署延迟。

缓存上的2.6秒**不是六专家部署推理耗时**。FULL六专家的旧D30完整指定VAL前向46.008214秒/CPU41.226216秒只是原环境实测参考；六专家需要三倍于单个C_s的专家数量和同seed角色调用总量，但未测单C端到端延迟/内存，不将46秒机械除三作为新的实测。六模型可串行或并行而峰显存不同，不能把数量倍率等同精确墙钟倍率。

继承FULL六专家训练/预训练/个人选点和Ccap沿原D27/D29/D30账本，至少44,841,995个异阶段更新；CAL helper沿D33专家16,936,359更新/277.141118 worker小时，加D24共享T2,026,682更新/6742.5372秒。旧更新不是等量算力，也不能因D39不拟合就抹去模型成本；未重新测量的预处理/校准/推理继承不假装为精确全研究总量。每人的三T三W及其物理归一化/校准是部署依赖，未把它们打包成对未知人可直接推理的通用模型。

## 6. 验证、有限结论与接续

{audit}

全部十张表：11,430块/588人/12规则/54组/22配对摘要/1,078人配对/54LOFO宏/99LOFO配对/5,715旧C/2个原分数均值引用，均完整保留。轻量30文件ZIP1,042,943B，SHA6e780c61…本地逐大小/SHA/CRC通过。三canonical图实际查看，图1/3仅布局V02；所有波形/目标/权重/缓存均留2203。

**保留C6为当前内部性能候选**，同时保持它是普通固定六专家ensemble、增加模型成本、重复暴露CAL/VAL且无独立新确认的限制。结果支持该给定系统在当前评分支持上的实际相关改善，不证明连续性/生物学机制，也不能据已见人个人checkpoint推出未知19人或外部通道映射可用。

下一步按协调范围先查既有ds004408轻量历史：哪些split已评分/开发、个人模型和19人通道/校准映射是否可复用。当前不下载、不读取信号或目标、不做NN/fit、不以新结果反选外部子集。部署/校准和外部新评估需其实际接口/暴露状态成立后再明确；不从本轮阳性自动开启新架构、权重搜索或宣称SOTA。整体科研goal ACTIVE。
'''
    (ROOT/'REPORT.md').write_text(body,encoding='utf-8',newline='\n');print(json.dumps(dict(chars=len(body),FULL_C6=float(lookup['FULL','C6']['r']))))
if __name__=='__main__':run()
