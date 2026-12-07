"""Assemble Chinese D37 prose from mirrored scalar evidence, never scientific arrays."""
import csv
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'reports/pub_01/s03/incremental_continuity/residual_probe/run01'
DATA=ROOT/'results'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def rows(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def fmt(v):
    if isinstance(v,float):return f'{v:.9f}'
    return str(v)
def table(items,columns):
    lines=['| '+' | '.join(label for key,label in columns)+' |','| '+' | '.join('---' for _ in columns)+' |']
    lines+=['| '+' | '.join(fmt(r.get(key,'')) for key,label in columns)+' |' for r in items]
    return '\n'.join(lines)
def run():
    c=read(DATA/'COMPLETED.json');ex=read(DATA/'EXIT.json');assert c['passed'] and ex['exit_code']==0
    roles=read(DATA/'report_v01/ROLE_SUMMARY.json');pair=read(DATA/'report_v01/PAIR_SUMMARY.json')
    lofo=read(DATA/'report_v01/LOFO_DESCRIPTIVE.json');selection=read(DATA/'INNER_SELECTION_FROZEN.json')['choices']
    audit_path=ROOT/'coordinator_audit_v01/COMPLETED.json'
    audit='协调独立审计尚未在本地取得最终回执，当前不提前写独立PASS。'
    if audit_path.exists():
        a=read(audit_path);ae=read(audit_path.parent/'EXIT.json');assert a['passed'] and ae['exit_code']==0 and ae['true_Popen_wait']
        audit=f"""预冻结协调独立审计真实PASS/Popen.wait EXIT0。105,771检查最大差{a['max_abs']:.9g}，原atol2e−10/rtol2e−8未改。全10模型/232向量身份、124,524内层标量的选择复核、12,683外层段/539人及所有聚合、TRAIN响应均值与尺度核验通过。另按预定每family首record首段四条原EEG共15,360点×四输出61,440值点检。科学段{a['wall_seconds']:.6f}秒/CPU{a['CPU_seconds']:.6f}秒，外层真实wait{ae['wall_seconds']:.6f}秒/RSS{a['RSS_peak']:,} B。0重新拟合/0专家NN，**不是全部原EEG预测重算、全部inner数组重算或ridge重求解**。原 [COMPLETED](coordinator_audit_v01/COMPLETED.json) 和 [真实EXIT](coordinator_audit_v01/EXIT.json) 保留；最终图文接纳由协调另记。"""
    delta=roles[2]['r']-roles[0]['r'];dmse=roles[2]['MSE']-roles[0]['MSE']
    seed_rows=rows('PAIR_SEEDS');families=rows('FAMILY');allrules=rows('RULES')
    choice_rows=[]
    for f,v in selection.items():
        for role in ['residual','direct']:choice_rows.append(dict(family=f,role=role,**v[role]))
    report=f'''# D37：强固定融合残差的跨声源线性可预测性诊断

本轮唯一正式计算已结束，真实worker `Popen.wait` 退出0。原85条CAL、49人、四个source_family上的嵌套留源评估完成10次实际分解、232个实际系数向量；没有新增专家NN、神经网络优化或旧VAL/test读取。相同1,153段、每段3,840点上，三seed等权的固定C为r **{roles[0]['r']:.9f}**，加EEG残差探针后为 **{roles[2]['r']:.9f}**，差 **{delta:+.9f}**；MSE差 **{dmse:+.9f}**。这是CAL上的函数类诊断，不能直接把其绝对r与D30/D33开发VAL的C/K作排名，也不能据普通ridge称SOTA或方法创新。

本轮保留完整内层九λ证据、全部11外层规则、逐人/逐family/逐段表及真实成本；没有按外层成绩再挑λ、seed、受试者或时间窗口。下文的留一family敏感性仅重新聚合已存OOF标量，不参与选择。

## 1. 问题、输入与信息边界

D36显示高共同残差和较低高频预测功率，但共同的−target项就能造成高残差相关，不能据此认定存在可学EEG成分。本轮只问：在固定强C之外，现有64通道EEG、未来lead0…32采样点的有界线性函数，能否在未参与probe训练的source_family上带来物理包络相关改善？同输入直接预测目标及无EEG截距控制用于区分额外EEG信息与均值校正。

输入为D33 fold0的HELD缓存：三个T和三个W物理输出、同坐标目标，C_s=(T_s+W_s)/2。对应专家在共享426记录层面已排除校准family，个人适配也未用本85条校准记录。此处没有重跑专家、修改C或用IS输入。源排除并不等于这些记录从未参与此前架构/预算开发；它们也不是新的独立确认集。

85条CAL实际覆盖audiobook_1、audiobook_2、audiobook_10、audiobook_12，共49人。沿D36实际Hann有效支持，自每record首有效点1开始取完整3,840点不重叠段，合计1,153段、4,427,520个目标点；未纳入完整段的尾部按原定义保留在上游而不混入本分数。所有lead32都在原record内，最小末边界余量665点；没有填充、跨record取样或为了probe另裁头。EEG直接FP64读取，不复用D28/D33的旧norm、不经float32回绕。

特征为x(t)=[EEG(t),…,EEG(t+32)]，lead优先、各lead内64通道，共2,112个非截距特征。64Hz下最大未来权限500ms，是固定C允许时间权限的子集，**不是在线因果解码**。只读这些CAL EEG和既有HELD缓存；原开发VAL、旧test、外部数据均未打开。

## 2. TRAIN统计、目标与嵌套选择

每个实际TRAIN集合重新计算统计；人员权重为1/(TRAIN人数×该人在TRAIN的总目标点数)。先对各人全部合法段点等权，再对人员等权。特征均值/标准差、常量列、四响应均值与可选响应尺度均来自该TRAIN。四响应是y−C_1024、y−C_2026、y−C_31415和直接y。截距不正则；响应缩放在求解后代数还原，λ作用于人等权mean-Gram，不能与未归一化sum-Gram的λ混称。

四个outer各留一个family。每个outer在其余三个family中依次留一作inner验证，逻辑12个inner训练划分实际只有六种两family集合；同一TRAIN权重解合法复用于其两个验证family。六组各解九λ×四响应=216向量。四outer仅按已冻结选择解三个残差和一个直接目标，共16向量；合计10次分解、232向量，逻辑使用448次，不是448次独立训练。

λ固定为10^-6、10^-5、10^-4、10^-3、10^-2、0.1、1、10、100。每个候选先算段内物理包络r/MSE，再先汇人内段、后汇人；残差分支按三seed `C_s+预测残差_s` 的物理r等权共享一个λ，直接y另选一个。主选r最大，严格r相同才比较较低MSE、再较大λ，无epsilon择优。全部四outer的inner选择先写INNER_SELECTION_FROZEN，才生成outer四列预测和评分。未给outer生成九λ网格，也未按残差自身r作选择。

真正常量目标或预测记r=0并另列退化标志，非有限输入/预测/得分直接失败，不能用0掩盖NaN。评分保持段PCC，未把所有段拼成长序列再算r。

## 3. 完整主结果与图1

![图1：外层主结果](results/report_v01/01_OUTER_MAIN.png)

图1左为49人宏r，右为MSE；前三组柱为三seed等权平均，黑点为各seed。C、C+TRAIN残差均值、C+EEG残差使用同一三个专家配对；直接EEG→y和TRAIN y均值各仅一个共享响应，不是额外三seed独立重复。截距不改变PCC，因而C和C+TRAIN均值的r应相同，MSE可改变。EEG残差相对C的均值差为{delta:+.9f}，必须同时看三个seed和family/人员分布，不能只挑改善者。MSE变小也不自动满足本项目相关性能目标。

实际C+TRAIN均值的MSE为{roles[1]['MSE']:.9f}，单独增加EEG后再降{roles[2]['MSE']-roles[1]['MSE']:+.9f}，约{100*(roles[0]['MSE']-roles[1]['MSE'])/(roles[0]['MSE']-roles[2]['MSE']):.3f}%的总MSE改善已经由截距完成。直接EEG→y的r={roles[3]['r']:.9f}明显高于常量0，但远低于C；同时它的MSE反而更低，说明低MSE排序不能替代本项目PCC目标。这也不支持“EEG完全无目标信息”，只显示所提取线性分量未提高强C的相关。

{table(roles,[('role','角色'),('r','三seed均r/单直接响应r'),('MSE','均MSE')])}

全部11条实际规则：

{table(allrules,[('rule','规则'),('people','人数'),('r','r'),('MSE','MSE')])}

## 4. 人员配对、图2及效应范围

![图2：49人配对](results/report_v01/02_PAIRED_PEOPLE.png)

图2两面分别把C+EEG残差与原C、C+TRAIN残差均值比较；横轴为固定49人顺序，纵轴为物理r差，各seed用一致颜色。每点来自该人的全部外层OOF合法段，不是每点独立随机试验。三seed由同一目标和同一人员产生，不能把147点作为独立样本。截距的r不变门已逐段通过，因此两面应表达同一相关效应；这也排除把r改善解释为仅均值偏移。

{table(pair,[('seed','seed'),('right','参照'),('people','人'),('positive','正差人数'),('negative','负差人数'),('zero','零差'),('mean_delta_r','均Δr'),('median_delta_r','中位Δr'),('minimum','最小'),('maximum','最大')])}

配对CSV保存全部294行。这里的正负人数是描述性计数，没有预注册显著性阈值、独立确认或多重比较校正；未把小均值差自动解释为稳定可部署收益。

原C参照下三seed分别13/12/16人正差、36/37/33人负差，三个中位数均负。散点中确有个别人正差约10^-3，但整体均值和多数人员方向均不支持保留本残差校正。两面不是独立复制，而是同一PCC对常量截距不敏感的数值结果。

## 5. family异质性、图3和留一敏感性

![图3：逐family效应](results/report_v01/03_FAMILY_EFFECTS.png)

图3左为C+EEG残差相对C的r差，右为MSE差，按四个外层family显示三个seed。每个family先在该family内汇人，再汇这些实际贡献人，人数写在图标题；不同family人员重叠，不能当四个独立随机群体。四fold的probe训练人数和记录数不同：留book1时部分评估人无probe TRAIN，但共享线性映射仍可部署；不能把本轮解释成147个个人probe或未知人员泛化。

实际四family×三seed的12个r差全部为负；book10降幅较大，但仅4人贡献。MSE在book1/book12下降、book10/book2上升，说明均值偏移的来源依赖明显，不能把总体MSE下降称所有来源均改善。下列12个留一family重聚合的r差也全部为负；这加强当前固定函数类的阴性方向，但不是12次独立实验。

{table(rows('PAIR_FAMILY'),[('seed','seed'),('left','角色'),('right','参照'),('family','family'),('people','贡献人数'),('delta_r','Δr'),('delta_MSE','ΔMSE')])}

下面仅从已保存的outer段r重新汇总，删除某family后重新做该人的剩余段平均，再对有剩余段的人平均。人员数随删除family改变，不能与全49人结果当严格相同支持的因果比较；没有据此选择或重训。

{table(lofo,[('dropped_family','删除family'),('seed','seed'),('people','剩余人数'),('delta_r','C+EEG−C Δr')])}

## 6. 内层选择、图4与完整候选证据

![图4：内层九λ](results/report_v01/04_INNER_SELECTION.png)

图4每面对应一个outer未见family；横轴为对数λ，纵轴为inner物理人宏r，橙线是三seed残差校正的等权r，绿线是直接目标r，星标为已选点。各面纵轴按实际值显示，不能把面板视觉斜率作为跨family绝对强弱证据。这些是开发选点曲线，不是九次独立确认；边界最优也未触发扩λ网格。直接y和残差角色的训练目标、部署输出不同，二者曲线不能脱离固定C解释。

四outer的残差角色均选λ=100，即预定网格中最强收缩；它倾向于压低EEG校正而靠近截距控制。直接目标分别选择1/0.1/1/1（按book1/10/12/2顺序）。这与外层“直接y有弱信息、加到强C无r收益”的结果相容，但不能证明任意更强正则、非线性或其他时延必然无效；本轮未再搜索这些方向。

{table(choice_rows,[('family','outer family'),('role','选择角色'),('alpha','λ'),('r','inner r'),('MSE','inner MSE')])}

全部144个四响应候选、所有逐人/逐段inner证据见results/INNER_CANDIDATES.csv、INNER_PEOPLE.csv和INNER_SEGMENTS.csv；完整文件保留，主文不将124,524行逐段评分展开为独立证据。残差三seed共享λ，直接目标只有一份响应；outer仅解已选择的四向量。

## 7. 资源、实际工作量、继承与退出

正式worker wall **{c['wall_seconds']:.6f}秒**、进程CPU **{c['CPU_seconds']:.6f}秒**、峰RSS **{c['RSS_peak']:,} B**；外层监督等待wall **{ex['wall_seconds']:.6f}秒**。CPU时间可以超过wall，16线程不是16次独立实验。保护上界为16核/RSS16GiB/wall4h/根256MiB/SATA保留64GiB，均非ETA。85份2112² FP64下三角记录矩只常驻RAM共3,033,169,920 B；没有持久每段Gram或74.81GB全设计。正规方程和源/输入绑定已在正式运行内检查。

{table([dict(key=k,value=v) for k,v in c['counts'].items()],[('key','实际计数项'),('value','值')])}

四列OOF净141,680,640 B，原始系数向量总量3,921,728 B；各TRAIN列统计、响应均值、系数/截距及OOF数组留2203。Windows仅白名单代码/配置/标量CSV、静态图、报告和路径/hash；没有回传NPY/NPZ、完整时域预测或EEG。复用既有专家不等于零继承成本：D33 helper专家297项原训练16,936,359更新/277.141118 worker小时，D24 fold0三套T共享链2,026,682更新/6,742.5372秒，合计最低18,963,041不同阶段optimizer更新；更新非等量算力，还继承预处理/统计/Ccap及原CAL推理成本。这里没有复用D33小gate、IS/FULL专家路径，所以不把它们全部机械加到本probe；未重新测量的推理继承成本明确不冒称精确总CPU账。D33完整成本与早期工程失败仍在其原报告，不因本轮没有NN而抹去。

正式supervisor3535827/UID1012/ticks152524728、worker3535828/UID1012/ticks152524732，实际自身CPU0–15/OMP16/CUDA空；原唯一运行完成后真实Popen.wait exit0，非仅看到COMPLETED文件。初始纯合成V01/V02、原源和工程修补历史均保留；两次合成72个mock向量不计为真实CAL拟合。未新增真实pilot、恢复或自动重试。

## 8. 核验范围与结论边界

{audit}

生产自检包括255输入stamp/15源与小资产、实际HELD缓存SHA、完整mask/lead边界、TRAIN人员点权重、10/232预算、正规方程、有限值、逐段截距r不变与11规则共同支持。白名单镜像和静态图解读属于交付验证，不代替独立数值审计。

本轮最多支持或否定**当前四family、已见人员、未来0…32点、共享人等权线性ridge**这一函数类的残差可预测性。它不能证明全部EEG信息已尽、不能推出长记忆/非线性一定有效，也不应由D36谱残差形态直接跳到新loss。来源与人员混杂、四family少、历史开发暴露、固定专家与未来权限都限制外推。没有生成新的VAL成绩，任何OOF阳性仍需协调决定是否值得下一有界验证；当前不自动新增神经网络、滤波/lag/λ网格或融合调参。主目标超过强C/K并形成方法学证据仍未完成。

## 9. 完整材料

- results/：原完整COMPLETED、真实EXIT/监督退出、自身身份、输入与协议绑定、所有inner/outer标量表。
- results/report_v01/：四张实际查看的canonical图、角色/人员/留family汇总及纯标量后处理完成回执。
- PLAN.md：冻结矩阵、原准备与实际启动事实；PREPARATION_CHECK.json保留实际字节与AST结果。
- COORDINATOR文件：独立执行审阅、预定审计范围、最终数值/全文审阅由协调维护，不用本报告的描述代替未取得的回执。

报告不把技术退出成功、无EEG截距的MSE改善或一次探索性均值变化当作SOTA。下一步只有协调据完整证据书面审定后执行。
'''
    (ROOT/'REPORT.md').write_text(report,encoding='utf-8',newline='\n')
    print(json.dumps(dict(report=str(ROOT/'REPORT.md'),chars=len(report),delta_r=delta,delta_MSE=dmse),ensure_ascii=False))
if __name__=='__main__':run()
