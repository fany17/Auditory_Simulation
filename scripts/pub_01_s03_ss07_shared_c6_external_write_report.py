"""Chinese D41 report from completion-gated lightweight scalar evidence only."""
import csv
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
PARENT=BASE/'reports/pub_01/s03/incremental_continuity'
ROOT=PARENT/'shared_c6_external/run01'
RESULT=ROOT/'results'
RIGHT=['C_1024','C_2026','C_31415','T3','W3']
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def table(values,fields):return '| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'+''.join('| '+' | '.join(str(r[k]) for k in fields)+' |\n' for r in values)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,s):
    p=ROOT/name;assert not p.exists();p.write_text(s,encoding='utf-8',newline='\n')
def run():
    done=read(RESULT/'COMPLETED.json');audit=read(ROOT/'coordinator_audit_v01/COMPLETED.json')
    assert done['passed'] and audit['passed'] and read(RESULT/'EXIT.json')['exit_code']==0
    rr=rows(RESULT/'RULES.csv');people=rows(RESULT/'PEOPLE.csv');pairs=rows(RESULT/'PAIR_SUMMARY.csv');pp=rows(RESULT/'PAIR_PEOPLE.csv');clips=rows(RESULT/'CLIPS.csv')
    names=sorted({r['clip'] for r in clips});idx={(r['rule'],r['clip']):r for r in clips};delta=[];description=[]
    for clip in names:
        for ref in RIGHT:delta.append(dict(clip=clip,reference=ref,people=idx['C6',clip]['people'],delta_r=float(idx['C6',clip]['r'])-float(idx[ref,clip]['r']),delta_MSE=float(idx['C6',clip]['MSE'])-float(idx[ref,clip]['MSE'])))
    for ref in RIGHT:
        cp=[r for r in delta if r['reference']==ref];pr=[r for r in pp if r['right']==ref]
        description.append(dict(reference=ref,clip_r_positive=sum(r['delta_r']>0 for r in cp),clip_r_negative=sum(r['delta_r']<0 for r in cp),clip_MSE_worse=sum(r['delta_MSE']>0 for r in cp),person_MSE_worse=sum(float(r['delta_MSE'])>0 for r in pr)))
    person_r=[];person_m=[]
    for subject in sorted({r['subject'] for r in people}):
        c=next(r for r in people if r['subject']==subject and r['rule']=='C6');lookup={r['right']:r for r in pp if r['subject']==subject}
        person_r.append(dict(subject=subject,C6_r=c['r'],**{ref:lookup[ref]['delta_r'] for ref in RIGHT}));person_m.append(dict(subject=subject,C6_MSE=c['MSE'],**{ref:lookup[ref]['delta_MSE'] for ref in RIGHT}))
    inherited_source=PARENT/'personal_c6_seen_transfer/run01/COST_LEDGER.json';old=read(inherited_source);stages=old['inherited_stages'][:2]
    assert sum(r['actual_updates'] for r in stages)==17311865
    costs=read(RESULT/'INFERENCE_COSTS.json');current={key:dict(model_records=sum(r['architecture']==key for r in costs),wall_seconds=sum(r['wall_seconds'] for r in costs if r['architecture']==key),CPU_seconds=sum(r['CPU_seconds'] for r in costs if r['architecture']==key)) for key in ['T_READOUT_ONLY','W_NN']}
    ledger=dict(shared_stages=stages,actual_inherited_updates=sum(r['actual_updates'] for r in stages),historical_worker_seconds=sum(r['worker_seconds'] for r in stages),source=dict(path=str(inherited_source.relative_to(BASE)).replace('\\','/'),sha256=sha(inherited_source)),new_stage=current,new_receipt=done,scientific_arrays_read=0,
        old_external_three_seed_wall_seconds=[33.869428873062134,33.64252328872681,28.028639793395996],old_external_scope='NN plus all four readouts/diagnostics; cannot isolate pure T extraction time',old_encoder_cache_windows=136287,old_encoder_extra_bridge_windows=543,closed_form_Ccap_preprocessing_and_other_exploration_cost_not_zero_or_fully_remeasured=True)
    save('COST_LEDGER.json',json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
    text=f'''# D41：共享六专家在既有ds004408上的探索性迁移

## 1. 主要结果与判断

共享C6在19人、380条旧外部记录上，人宏r为 **0.197086998821**、MSE为 **0.170116693478**。r高于三条双专家C（0.187948345676/0.193464166457/0.190101843916）、T3（0.175812915925）和W3（0.194691556853），但**MSE不胜W3的0.169263062609**。C6相对W3只有9人r提高、10人下降；均值+0.002395442不能写成多数人改善或全面更好。相对C2026的MSE改善仅约4.31e-6，不能凭该极小点差夸大精度收益。

本轮是**另一套共享系统**：原共享完整FT+Ccap T三seed和原Sea-Wave initial三seed固定平均，绝非D39/D40个人C6的外部确认。没有把Sparr个人ID映射给外部19人，没有114项个人训练，没有新拟合、目标标定、权重/seed/lag搜索。19人380条以前已用其他方案评分，结果属于“既有已查看外部数据上的探索性迁移评价”，不称新盲测、独立确认、SOTA或方法创新。

原完整运行和预冻结独立审计均实际EXIT0。以下三canonical图已逐张目视查看，正文保留所有12系统、五配对、19人反例与20片段条件表；指标取舍与继承成本不省略。总体科研goal保持ACTIVE。

## 2. 数据、模型与适配契约

ds004408 v1.0.8沿用原19人×20记录、988个完整3840块、3,793,445个原有效点，共同record长度合计4,413,567点。20音频片段是同一部《老人与海》朗读，不是20个独立故事/说话人；同19人反复听这些片段。先各块有效点Pearson/MSE，再人内全部块平均，最后19人等权。片段表是条件描述，不能平均20个片段宏分代替主宏或把380记录/988块当独立n。

原处理保持128→64模板/坏道/CAR、.5Hz高通、64Hz重采样与整record无标签gain，固定lag0，原TRAIN通道norm；本轮没有重复预处理或重新拟合任何gain。gain使用整条共同长度的未来EEG，属于离线/传导式输入适配，不是在线因果或无输入适配。没有个体电极几何，物理硬件gain仍UNVERIFIED，固定lag0不证明硬件同步；不能把未验证的物理单位/同步写成已经解决。

T为原共享FT epoch4和原正仿射/Ccap，各seed复用已存FP32 Z[45429,8,192]/P[45429,192]。旧协议中的“W”是D9 Transformer读出，**不是本轮Sea-Wave**。新T列明确为原Ccap而非P_FT*，沿原FP64 latent/P/平方项统计、3264→192读出、首4窗fallback及192/96 Hann。W只用D27 initial SELECTED，seed1024/2026/31415原selected epoch76/76/103，150,433参数Small适配、eval与原CORE4096/halo124；不是个人W或作者完整S2人口FT链。

三T网络各3,372,617参数及固定Ccap 626,880个数值，三W各150,433参数；原预算、目标和读出不同，不能把W强于T的观察归结成已证明的网络机制。T最多±190点/W±124点局部模型权限之外，输入gain本身使用全record未来信息，不能声称纯局部在线系统。

## 3. 图一：全部12输出规则

![图一：共享单专家、三C和六专家](results/report_v01/01_ALL_TW_C_AND_C6.png)

左为19人宏r，右为MSE；六单专家、三同seed跨架构C和T3/W3/C6全部列出。蓝/绿为T/W，灰为两专家C，橙为六专家C6，虚线仅为三C**分数均值**，不是C6波形。没有误差条、CI或显著性符号；均值差只能作本支持上的描述。

三W单专家r都高于三T；T3通过同架构平均提高到0.175813，仍低于三W及三C。W3达到0.194692，已高于三C；C6进一步到0.197087，但相对W3仅+0.002395442，且MSE反而+0.000853631。这支持固定共享平均在本支持上最高的r点分数，不能说它在相关、误差、个体和计算上支配W3，也不能据T较弱、W较强证明某一机制。

{table(rr,['rule','people','r','MSE'])}

每条C两专家、T3/W3三专家、C6六专家。先平均物理波形再算r，不是平均r；C6仅一套系统，没有三次独立C6重复。共享/个人权重、通道与目标适配、数据来源和人数都不同，不能将本轮0.197087直接与D40个人test_seen0.217269或D39个人VAL0.239610作同协议绝对排名。

## 4. 图二：完整19人配对与反例

![图二：19人全部固定配对](results/report_v01/02_PAIRED_PEOPLE.png)

横轴固定19人顺序，上为C6减五参考的人宏r，下为MSE差；r正、MSE负才是各自改善。C6对三C的r正者为18/16/16人，仍有1/3/3人反例；对T3正18、负1。**对W3正9、负10，且15人MSE变差。** 均值r提升由不同幅度的个体差贡献，不是多数人都受益；五配对共享同一个C6与参与者，不能扩为五份独立证据。

{table(pairs,['right','people','delta_r','delta_MSE','positive_r','negative_r','zero_r'])}

{table(description,['reference','person_MSE_worse','clip_r_positive','clip_r_negative','clip_MSE_worse'])}

相对C2026的整体MSE几乎持平，19人里仍9人MSE更差；不以总体极小正面差否定这些反例。没有追加bootstrap、p值或显著性门，不能将19个条件人宏差升级成无偏新测试结论。完整95人配对及19人r/MSE表在附表和[PAIR_PEOPLE](results/PAIR_PEOPLE.csv)。

## 5. 图三：20片段条件差与成本

![图三：同一小说片段与当前计算](results/report_v01/03_CLIP_AND_COST.png)

上排以同一19人分别在20片段内求宏差，左r右MSE，各颜色对应相同参考，零线不变。对C1024、C31415与T3的20条r差全正；对C2026有clip19为负；相对W3则clip02/03/04/10/11的r下降，共15正/5负。W3的MSE在18/20片段优于C6；相对C2026也有8个片段MSE反例。不能只展示clip13等正差或把20个片段当独立故事复现。

下左约3.300秒是本轮固定T读出/融合的逐record计时和，约16.533秒是新W NN逐record计时和；T的旧encoder/head与全部训练为继承成本，未在本次重跑。两柱不是总部署延迟、不是同计算负载。下右明确1/2/3/6专家，不能将C6当前缓存复用写成未来新record无需T神经前向，或将六专家优势称同算力。

{table(delta,['clip','reference','people','delta_r','delta_MSE'])}

## 6. 原T桥接、V02输入绑定与实际退出

V01纯生成数据合成真实EXIT0：原FP64 readout拆分/密集式最大差4.44e-16、Hann恒等1.93e-16；无科研数组/NN/optimizer。协调补充输入身份后，V02仅driver增加380个processed EEG和20个目标的原SHA各一次核验、再复用stamp；run只改两处协议标签，synthetic字节不变。原V01源/协议/回执保留，没有覆写或重复真实工程。

六旧Z/P共942,016,512B和三W selected已实际按原SHA核过，V02复用未变stamp；400个输入文件SHA也逐旧协议通过，保证W读到生成旧T缓存的同一处理后输入，不仅是重新采stat。没有读19GB raw、下载或预处理。正式协议SHA `8ee7700fc24ef4781f024017b8189af1a804c59dac897f62063fd3aeda1cb035`，44源/依赖绑定不变。

完整T三seed136,287个native窗仅从Z/P重建，共2964原块r/MSE先桥接：maxr1.11e-16、MSE0，原绝对1e-12门未改；桥写成功后才构造W并新前向。T阶段临时cache W槽位NaN明确禁止评分，W填齐后全列finite，无删块/删人。全部11856块无常量预测，原目标均保持有限/非常量。

原supervisor3558912/UID1012/ticks153365020、worker3558915/UID1012/ticks153365033，PREIMPORT自身核CPU0–3/be77 GPU，正式科学wall75.423104秒/CPU42.554732秒，真实父wait77.071332秒，EXIT和监督均0。峰RSS2,027,204,608B、CUDA reserved33,554,432B，保护4CPU/RSS8GiB/CUDA4GiB/1200秒/根512MiB均未超。总wall还含IO/cache保存/评分/身份检查，不能把它或两柱直接当在线解码时延。

实际新W1140模型-record/3534调用/13,830,879输入sample-times；T新增NN0、重建1140模型-record。EEG380读取、20个唯一目标/380个record view、0个人权重/fit/标定/选择。12规则11856块/228人/240片段/95配对/5摘要及2964原T桥完整。新七列FP64+bool mask NPY为251,670,599B，全部波形、Z/P、参数及target留2203。

Windows镜像仅34个显式白名单轻量文件，ZIP1,194,916B/SHA `bd4cc6560012518afc0288fedae1eb643234be4416581a498e396dfd22337e6c`，CRC及逐大小/SHA通过；不回传NPY/PT/NPZ、norm/affine值、原信号或权重，不把manifest中的SHA清单当参数部署包。

## 7. 继承成本与独立复核

共享模型的已审计原训练成本如下，复用也不能记0。来源为[D40已审计成本源](../personal_c6_seen_transfer/run01/COST_LEDGER.json)，本轮仅取其中两项共享阶段，绝不把个人48人阶段算进新共享系统。

{table(stages,['stage','fits','actual_updates','selected_prefix_updates','worker_seconds'])}

合计17,311,865个异阶段实际更新、历史worker wall之和{ledger['historical_worker_seconds']:.6f}秒（{ledger['historical_worker_seconds']/3600:.6f}小时），不是并行日历时长或等量算力。W含原三seed201轮完整initial成本，而非只截77/77/104选中轮数；T含原共享预训练、head与FT。另继承Ccap闭式编码/统计及原预处理，未重新测量者不填0。原三seed外部旧实验wall约33.869/33.643/28.029秒，含旧T NN、四角色读出与诊断，不能抽成纯T提取时间或掩去136287原窗+543桥窗的成本。完整[COST_LEDGER](COST_LEDGER.json)保留来源与当前分账。

预冻独立审计worker3559389/UID1012/ticks153377083真实Popen.EXIT0。142238检查覆盖全11856块/228人/八表、760缓存、20原目标，最大差1.6098e-14；并独立核全部原T桥。预定首record三T缓存固定代数/Hann及三W原EEG首core点检均0差，**0额外T NN、3次有限W NN，不是全380 EEG/全部W重放**。科学wall3.227962秒/CPU3.828610秒、父wait3.804965秒，与正式成本分开，无refit/校准。见[数值审阅](COORDINATOR_NUMERIC_REVIEW.md)及[原回执](coordinator_audit_v01/COMPLETED.json)。

技术结果有限制通过。共享C6是本轮最高r点分数候选，但不胜W3的MSE/多数人r/计算成本；保留该指标取舍，不能称全面优越或推断T/W差异已证明机制。已暴露外部、单一叙述、离线全record gain及物理增益未验证共同限制结论；整体目标未完成。D41不追加调权、lag、gain或训练。后续仅按协调范围，用既有元数据核共享系统在旧test_heldout的可部署接口，不读该test数组或新成绩，不自动扩大矩阵。

## 附表A：完整240条片段宏结果

{table(clips,['rule','clip','people','r','MSE'])}

## 附表B：全19人C6相关与五配对差

{table(person_r,['subject','C6_r',*RIGHT])}

## 附表C：全19人C6 MSE与五配对差

{table(person_m,['subject','C6_MSE',*RIGHT])}

完整[块表](results/BLOCKS.csv)、[人表](results/PEOPLE.csv)、[原T桥](results/ORIGINAL_T_CHECKS.csv)、[当前分阶段成本](results/INFERENCE_COSTS.json)、[真实退出](results/EXIT.json)与源均保留。原20片段/19人/3seed不是三组可相乘的独立样本数。
'''
    # This report sits under shared_c6_external/run01, so the sibling link uses ../../.
    text=text.replace('(../personal_c6_seen_transfer/run01/COST_LEDGER.json)','(../../personal_c6_seen_transfer/run01/COST_LEDGER.json)')
    save('REPORT.md',text)
    save('REVIEW.md','''# D41 技术、接受与父任务一致性审阅

- **Technical：PASS_WITH_LIMITATIONS。** 原运行真实EXIT0、T全部2964桥先过原1e-12门才W一次1140model-record/3534调用；400输入SHA与旧6cache/3W身份绑定。全12规则/11856块/228人/240clip/95配对完整。预冻独立142238检查max1.61e-14、首record三T缓存代数与三W有限点检均0，不声称全EEG重放或0审计NN。三图已逐张实际查看，34轻量文件CRC/SHA通过，无科学payload回传。
- **Acceptance：PASS_WITH_LIMITATIONS，明确指标取舍。** 共享C6 r.197086998821整体超过三C/T3/W3，但MSE .170116693478劣于W3 .169263062609；相对W3仅9人r正/10负、15人MSE更差。保留全部人及片段反例，不称全面优越、稳定未知人增益或已证明机制。三seed/20片段不构成C6独立重复。
- **Parent consistency：PASS。** PUB-01-S03_SS07公开边界不变。严格共享模型，不映射个人49人模型至外部19人；原380条旧暴露、单叙述及离线全record gain限制保留，未作新blind/SOTA/创新声明。0新fit/校准/lag/gain/权重搜索、无新下载、无患者或远端Git，目标仍ACTIVE。

REPORT逐图解读三图，完整12/五对比/100片段差/240片段/19人两指标和继承成本。最终全文/图文独立终验另由协调绑定；此执行者审阅不冒称已得到其全文批准。矩阵结束不自动扩训练，下一仅已授权旧test_heldout元数据接口核查。
''')
    save('NEXT_SCOPE.md','''# D41之后：仅核旧test_heldout的共享部署接口

D41结果与原矩阵封存。共享C6最高r点分数伴随MSE及个人对W3反例，不根据旧外部成绩改权重、gain、lag或拟合；不把共享系统冒称个人C6外部确认，整体goal仍ACTIVE。

协调唯一下一准备范围为0数组/0NN/0fit：查既有清单与代码，核同一共享T/W/C6能否直接用于既有test_heldout，给实际人/记录、原TRAIN/VAL人员及record交集、既往成绩暴露、原mask/phase、可复用旧T缓存及固定12规则的精确推理/cache预算。只交一页实际接口，不泛查新数据/架构，不读取该test数组或新成绩、不训练。

如既有T缓存属于不同encoder或读出源，必须明确不能复用并按源说明必要新增预算；不默换权重或调用旧test入口。具体执行仍待协调据实际接口给唯一决定及一次源码核对，不重复索取已给人类授权，也不将本页当自动推理权限。
''')
    print('REPORT SHA',sha(ROOT/'REPORT.md'))
if __name__=='__main__':run()
