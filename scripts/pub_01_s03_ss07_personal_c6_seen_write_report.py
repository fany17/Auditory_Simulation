"""Build Chinese D40 interpretation only from mirrored scalar evidence."""
import csv
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
PARENT=BASE/'reports/pub_01/s03/incremental_continuity'
ROOT=PARENT/'personal_c6_seen_transfer/run01'
RESULT=ROOT/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def table(values,fields):
    return '| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'+''.join('| '+' | '.join(str(r[k]) for k in fields)+' |\n' for r in values)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,text):
    p=ROOT/name;assert not p.exists();p.write_text(text,encoding='utf-8',newline='\n')

def run():
    done=read(RESULT/'COMPLETED.json');protocol=read(ROOT/'PROTOCOL_V01.json');audit=read(ROOT/'coordinator_audit_v01/COMPLETED.json')
    assert done['passed'] and read(RESULT/'EXIT.json')['exit_code']==0 and audit['passed']
    rr=rows(RESULT/'RULES.csv');by={r['rule']:r for r in rr};pp=rows(RESULT/'PAIR_PEOPLE.csv');pairs=rows(RESULT/'PAIR_SUMMARY.csv');st=rows(RESULT/'STORIES.csv');people=rows(RESULT/'PEOPLE.csv')
    names=sorted({r['story'] for r in st});sidx={(r['rule'],r['story']):r for r in st};rights=['C_1024','C_2026','C_31415','T3','W3'];delta=[]
    for story in names:
        for ref in rights:delta.append(dict(story=story,reference=ref,people=sidx['C6',story]['people'],delta_r=float(sidx['C6',story]['r'])-float(sidx[ref,story]['r']),delta_MSE=float(sidx['C6',story]['MSE'])-float(sidx[ref,story]['MSE'])))
    # Exact deployed-person historical costs, using existing lightweight ledgers.
    subjects={r['subject'] for r in protocol['rows']}
    tp=PARENT/'personal_transformer_control/run01/report01/FIT_COSTS.csv';wp=PARENT/'seawave_seen_reference/run01/report01/FIT_COSTS.json';ip=PARENT/'personal_transformer_control/run01/saved_audit_v01/INHERITED_COSTS.csv'
    tr=[r for r in rows(tp) if r['subject'] in subjects];w=read(wp);wr=[r for r in w if r['stage']=='personal' and r['subject'] in subjects];wi=[r for r in w if r['stage']=='initial'];ti=rows(ip)
    assert len(tr)==len(wr)==144 and len(wi)==3
    cost=[dict(stage='T shared pretrain/head/FT',fits=len(ti),actual_updates=sum(int(r['updates']) for r in ti),selected_prefix_updates='see original stage selection',worker_seconds=sum(float(r['wall_seconds']) for r in ti),scope='inherited shared; excludes closed-form Ccap encoding/statistics cost'),
          dict(stage='W shared initial',fits=3,actual_updates=sum(r['actual']['optimizer_updates'] for r in wi),selected_prefix_updates=sum(r['used_prefix']['optimizer_updates'] for r in wi),worker_seconds=sum(r['committed_elapsed_seconds'] for r in wi),scope='committed historical training; original selected epoch retained'),
          dict(stage='T personal48 x3',fits=144,actual_updates=sum(int(r['updates']) for r in tr),selected_prefix_updates=sum(int(r['selected_prefix_updates']) for r in tr),worker_seconds=sum(float(r['worker_elapsed_seconds']) for r in tr),scope='all attempted updates including patience after selected epoch'),
          dict(stage='W personal48 x3',fits=144,actual_updates=sum(r['actual']['optimizer_updates'] for r in wr),selected_prefix_updates=sum(r['used_prefix']['optimizer_updates'] for r in wr),worker_seconds=sum(r['committed_elapsed_seconds'] for r in wr),scope='committed full historical personal attempts; no new fit')]
    costs=read(RESULT/'INFERENCE_COSTS.json');inference={a:dict(model_records=sum(r['column'].startswith(a) for r in costs),wall_seconds=sum(r['wall_seconds'] for r in costs if r['column'].startswith(a)),CPU_seconds=sum(r['CPU_seconds'] for r in costs if r['column'].startswith(a))) for a in ['T','W']}
    ledger=dict(inherited_stages=cost,actual_updates_sum=sum(r['actual_updates'] for r in cost),historical_worker_seconds_sum=sum(r['worker_seconds'] for r in cost),stage_updates_not_equal_compute=True,excludes_unmeasured_preprocessing_and_closed_form_encoding=True,
        sources=[dict(path=str(p.relative_to(BASE)).replace('\\','/'),sha256=sha(p)) for p in [tp,wp,ip]],new_inference=inference,new_inference_receipt=done,model_checkpoint_bytes=sum(x['stamp']['bytes'] for x in protocol['weights'].values()),scientific_arrays_read=0)
    save('COST_LEDGER.json',json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
    msecounts=[]
    for ref in rights:
        sel=[r for r in pp if r['right']==ref]
        msecounts.append(dict(reference=ref,MSE_improved=sum(float(r['delta_MSE'])<0 for r in sel),MSE_worse=sum(float(r['delta_MSE'])>0 for r in sel),r_min=min(float(r['delta_r']) for r in sel),r_max=max(float(r['delta_r']) for r in sel)))
    pr=[];mr=[]
    for subject in sorted(subjects):
        c=next(r for r in people if r['subject']==subject and r['rule']=='C6');lookup={r['right']:r for r in pp if r['subject']==subject}
        pr.append(dict(subject=subject,story=c['story'],C6_r=c['r'],**{ref:lookup[ref]['delta_r'] for ref in rights}))
        mr.append(dict(subject=subject,C6_MSE=c['MSE'],**{ref:lookup[ref]['delta_MSE'] for ref in rights}))
    report=f'''# D40：固定个人六专家在旧 test_seen 的同人跨记录结果

## 1. 结果与证据边界

固定个人C6在48人旧test_seen上，人宏r为 **0.217269384528**、MSE为 **0.266400897174**。三条原C的r分别为0.208921285367、0.212275341834、0.208492780284；C6对三C及T3/W3的五个整体r差均正、MSE差均负。五story的全部25个r配对也为正，但其中3个MSE配对为负面方向。保留C6作为当前固定同人跨记录性能候选，不能把整体方向推成每人/每story两指标都改善。

本轮没有重新训练、校准或选择权重，只把原D29个人Transformer与D27个人Sea-Wave的三个seed共六个选中专家各前向一次，复用为12条规则。原唯一worker真实EXIT0；预先冻结的独立核验也真实EXIT0。三张canonical图已逐张实际查看，以下按图解释，不用文件名代替目视检查。

**POST-HOC INTERNAL EXPLORATORY。** 这些旧test_seen记录未进入本轮个人模型的TRAIN/VAL选点，但早在round01/D7/D10被其他方案评分，因此不是新的盲测或独立确认。它们是已见参与者的新记录，不能称未知人员泛化。普通六专家平均和更高推理成本不构成ICML新意或SOTA证据，整体科研goal仍ACTIVE。

## 2. 支持、权重与实际接口

原test_seen共69条/69人，现有49名个人模型只有48名有对应测试记录，唯一缺sub-001。只评价该预先由清单确定的48人，不补人或根据结果筛样本。与D29的426 TRAIN及49 VAL记录ID和EEG路径交集均空；目标story不在TRAIN，但audiobook_2/10的source_family进入过TRAIN，26/48人的个人TRAIN包含对应family。五story人数为22、4、7、6、9，人与story混杂，而非同人在五story之间反复测试。

原mask的596个完整3840点块、2,288,592有效点保留，无排除块。先原Hann有效点内算Pearson/MSE，再人内块均值，再48人等权；没有用块数/窗数替代独立人数。目标保持原包络物理数值尺度，没有按新test标准化或校准。全7152条块评分没有常量预测，原目标均保持有限且非常量；NaN不会被强制变成r=0或借此删人。

所有288个selected checkpoint在prepare实际核一次原SHA，再运行时复用原size/mtime；T144个中8项原选中−1，W144个中4项−1，均按原既定回退权重直接部署，没有重新选epoch。T固定原TRAIN通道norm、正仿射及Ccap变换/系数，W固定原物理输出；两者所有dropout关闭。T网络3,372,617参数，W150,433；每个T还依赖626,880个固定Ccap数值和统计。

T使用原192/hop96/global64及FP64 Hann，保留原69条phase_offset与总36,573 native窗。另21人的batch槽位填0，不读取其payload。原D29预测函数的VAL总窗30,500改为显式phase_total，未改变网络或重排48条；必要纯mock跨批/尾批/零填充检查逐位通过。W保留CORE4096/halo124连续原源。T有效上下文最多±190点，W为±124，均非在线因果且不同时间权限；同mask不等于同延迟/同计算量。

## 3. 图一：完整12规则与波形平均

![图一：完整单专家、三C与C6](results/report_v01/01_ALL_TW_C_AND_C6.png)

左右分别为48人宏r和MSE，柱形包括六单专家、三条同seed跨架构C、T3、W3、C6。蓝/绿代表T/W，灰为双专家C，橙为六专家C6；虚线仅为三C的**分数均值**，不是另一条波形或三次独立C6。图中没有CI或显著性符号，纵轴从0开始，小差异应结合下表精确数值。

跨架构双专家C总体已强于对应单专家。T3为0.209739669，与C1024/31415相近但低于C2026；W3为0.201594871，低于三C。C6为0.217269385，在给定支持上同时超过三C、两种同架构三seed平均与全部单专家，MSE也整体最低。这支持固定不同专家平均在本支持上的实际性能收益；没有把训练方式、模型容量或专家数量隔离成机制效应。先平均物理波形再评分，不能把三C的r平均当C6。

{table(rr,['rule','people','r','MSE'])}

不能把本轮r0.21727与D39 FULL旧VAL的0.23961或CAL的0.23597作同支持排名：人数、记录、故事与评分支持均不同。可说预先固定C6在三种已经暴露的支持上方向一致，不能把它们当三份独立新确认。

## 4. 图二：完整人配对与反例

![图二：48人五个固定配对](results/report_v01/02_PAIRED_PEOPLE.png)

横轴为固定48人顺序，顶部是C6减五个参考的人宏r，底部是对应MSE差；颜色在两panel中一致。r高于0为改善，MSE低于0为改善。整体方向一致不意味着个体全获益：C6对C1024/2026/31415的r正者分别47/39/45人，负者1/9/3人；对T3有8人负，对W3的48人r差均正。底部个体MSE离散明显，对C2026仍有12人MSE变差，不能只展示均值或删除负面个体。

{table(pairs,['right','people','delta_r','delta_MSE','positive_r','negative_r','zero_r'])}

{table(msecounts,['reference','MSE_improved','MSE_worse','r_min','r_max'])}

五个配对共享同一个C6、相同参与者和五故事，不能当五个独立实验或把C6当三seed重复。没有事后新增bootstrap、p值或选择显著性规则。完整240人配对在[PAIR_PEOPLE](results/PAIR_PEOPLE.csv)，文末保留每个人的r及MSE反例。

## 5. 图三：故事异质性与额外计算

![图三：五story及真实成本](results/report_v01/03_STORY_AND_COST.png)

上排是每个story内等人宏C6相对五个参考的r/MSE差。全部25个r差为正，最小为podcast_31对C2026的+0.000364550；它与audiobook_10_2等更大收益同时存在，不能把五story当均匀效应或独立复现。MSE有三项反例：podcast_22相对C31415为+0.005130418、相对W3为+0.004507376，podcast_31相对C2026为+0.001128595。因此“C6两指标在所有故事均更好”不成立。

五story中audiobook_10_2只有4人，audiobook_2_2有22人，个人与故事完全混杂，图不能区分故事/人群因果。下排左图是本轮各144个T/W模型-record实测推理wall之和，约18.037/9.642秒；它不含继承训练，不能当硬件无关延迟。右图明确单模型/C/T3或W3/C6分别1/2/3/6专家，C6的收益伴随更多部署计算，没有等算力控制。

{table(delta,['story','reference','people','delta_r','delta_MSE'])}

## 6. 运行、继承成本与保存

原supervisor3554021/UID1012/ticks153184980、worker3554024/UID1012/ticks153184994；自身PREIMPORT/STARTED核CPU0–3及be77 L40，正式科学段wall37.579458秒/CPU31.057621秒，真实父Popen.wait39.242898秒，原worker和监督均实际退出0，无恢复、重启、训练、校准或搜索。峰RSS1,471,676,416B，CUDA reserved281,018,368B、allocated255,176,192B，均在冻结8GiB/4GiB/1200秒保护内；保护不是ETA。

实际T144模型-record，1,314调用/83,991输入192窗/74,889保留窗，W144模型-record，1,800调用/7,623,909输入sample-times，与独立元数据全等。48个EEG和5个唯一目标文件，逐record48次EEG/48次目标访问；另21人、heldout、DTU、ds004408读取0。所有规则复用同一前向，不为新评分重复专家。正式七表完整7152块/576人/12宏/60story/240配对/5摘要/1三C分数均值参考。

服务器仅保存48条七列FP64物理输出+target及bool mask，NPY共137,063,487B。Windows白名单29文件、ZIP706,056B，原SHA `d35cd45ffb7b2b55daee6e5dbdb1c46880975cf2bc51865b676bd19e24377062`，全部CRC/大小/SHA核验通过；只含标量表、路径/权重身份清单、日志和三静态图，无NPY/PT/NPZ、参数或科学信号。288个部署selected文件共2,042,659,872B留服务器，不能把权重清单当已打包可公开部署模型。

实际部署48人的继承训练逐项按已存D29/D27账本重汇总，见[COST_LEDGER](COST_LEDGER.json)。不是把49人成本按48/49缩比，也不是只计最好epoch前缀。

{table(cost,['stage','fits','actual_updates','selected_prefix_updates','worker_seconds'])}

上述实际更新合计{ledger['actual_updates_sum']:,}，历史worker wall之和{ledger['historical_worker_seconds_sum']:.6f}秒（{ledger['historical_worker_seconds_sum']/3600:.6f}小时），含本轮288模型对应的个人训练与三seed共享T/W继承。各阶段更新的batch/监督/时长不同，不是等量算力，也不是并行日历时长。原Ccap闭式岭解及既有编码/统计、预处理和其他历史探索成本另沿冻结源，未测量部分不填0；原训练验证/选点成本不能因本轮0fit抹去。各人的patience末段、未选中更新也是原完整拟合成本，不能事后只留prefix作低成本声称。

## 7. 独立数值复核与验收界限

协调已预冻审计，真实worker3554554/UID1012/ticks153194009、Popen.wait EXIT0。77167项检查覆盖全部7152块/576人/七表、96缓存身份/原mask与原5目标逐点一致、288模型成本行和读取清单，最大标量差3.5527136788e-15；原门2e-12+2e-11×幅值未改。另预定sub-002首3840块三seed六个原专家点检：T用独立functional Direct+NumPy Ccap/Hann，W手工遍历原作者层；三T首B64、三W首4220点，T物理波形最大差6.1062e-16、W为0。**仅六个有限NN点检，不是完整288专家重放，也不是0NN的审计。**

独立科学段wall2.851729秒/CPU3.665885秒、父wait3.405194秒，与正式推理分账；无新fit/校准。真实[审阅](COORDINATOR_NUMERIC_REVIEW.md)及[原回执](coordinator_audit_v01/COMPLETED.json)保留。它确认保存结果/物理首块的一致性，不消除旧测试暴露、个人VAL选点、故事混杂、额外计算和普通ensemble的证据限制。

本轮Technical/Acceptance为有限制通过，保留固定C6同人跨记录候选，PUB父任务公开边界不变；整体目标未完成。D40不继续调权、挑seed、移时或根据测试分数延伸矩阵。下一仅依协调新范围，先核已授权ds004408共享系统的旧T缓存可复用性与W一次推理预算；共享系统不能冒称当前个人C6的外部确认，且19人380条本就已暴露，不开启114个人fit或新盲测宣传。

## 附表A：完整60条story宏结果

{table(st,['rule','story','people','r','MSE'])}

## 附表B：全48人C6相关与五配对差

{table(pr,['subject','story','C6_r',*rights])}

## 附表C：全48人C6 MSE与五配对差

{table(mr,['subject','C6_MSE',*rights])}

完整[7152块](results/BLOCKS.csv)、[576人](results/PEOPLE.csv)、[原调用成本](results/INFERENCE_COSTS.json)、[实际读取路径](results/ACTUAL_INPUT_READS.json)、[真实退出](results/EXIT.json)均保留。附表不是独立样本扩增，不能将块数、五配对数或三seed当独立参与者数。
'''
    save('REPORT.md',report)
    save('REVIEW.md','''# D40 技术、科学与父任务一致性审阅

- **Technical：PASS_WITH_LIMITATIONS。** 原唯一正式推理真实EXIT0，全部288模型-record/冻结调用/53唯一payload路径与七表完整；新接口只显式传原69phase总窗，原零槽位与192/96/Hann、W4096/halo124和读出尺度保持。预冻独立77167检查最大差3.55e-15；三T/三W首块有限原专家点检通过，不声称完整288 NN重放。三图已实际查看，全部29轻量文件CRC/SHA核验通过，科学cache和参数只在2203。
- **Acceptance：PASS_WITH_LIMITATIONS，保留固定C6候选。** C6 r .217269384528/MSE .266400897174，对预定五参考整体r均高/MSE均低；五story全部25 r差正。仍有个体反例和3个story MSE负面方向，三seed/五配对不是C6独立重复。48同人跨记录记录不等于未知人/全source-held、未暴露新test或SOTA；普通六专家平均没有形成方法新意。
- **Parent consistency：PASS。** PUB-01-S03_SS07公开研究范围、患者禁令、server2203科学读取/计算/存储与本地仅轻量报告不变。只开放48个明确旧test_seen记录，其他21、heldout、DTU和ds004408本轮读数0，0新fit/校准/调权/选epoch。没有从阳性自动扩大实验，goal保持ACTIVE。

完整REPORT含三图逐图中文解释、12系统、五配对、25故事差值、60story行和全48人反例；精确继承阶段/部署成本与原回执分账。最终全文/图文独立终验由协调另绑定，不将当前执行者审阅冒称已获其全文批准。D40矩阵封存后仅准备协调限定的旧外部共享接口，不重新打开D40调参。
''')
    save('NEXT_SCOPE.md','''# D40之后的唯一准备范围

D40固定个人C6旧test_seen复核已完整完成，r和MSE整体方向支持保留内部跨记录候选；原12规则和旧测试封存，不据结果再搜权重、seed、时移、lambda或校准。整体性能目标与方法新意仍未完成。

协调指定下一步先做**0数组/0NN/0fit的共享ds004408接口预算**：只读既有代码/清单，核三原共享FT+Ccap T输出缓存是否与原19人380条/988块、旧通道映射/全record无标签gain/lag0/评分mask及种子权重一致；若完整可复用，只需三原共享Sea-Wave W新增推理，固定12规则。共享专家权重与输出不是当前49人个人权重，不能称个人C6外部确认。

19人380条已全评分、旧外部W是D9 Transformer读出而非Sea-Wave。原缓存不完整或源身份不符必须如实说明，不擅自重提T、开启114个人fit、下载数据或把旧暴露变成新盲测。当前只交一份紧凑接口/预算，具体执行需协调据源码给唯一决定，不另加人类许可门；此文不等于已授权外部数组推理。
''')
    print('REPORT SHA',sha(ROOT/'REPORT.md'),'cost stages',cost)

if __name__=='__main__':run()
