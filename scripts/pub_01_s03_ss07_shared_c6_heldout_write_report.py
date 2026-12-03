"""D42 complete Chinese interpretation from mirrored scalar evidence only."""
import csv
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
PARENT=BASE/'reports/pub_01/s03/incremental_continuity'
ROOT=PARENT/'shared_c6_heldout/run01'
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
    done=read(RESULT/'COMPLETED.json');audit=read(ROOT/'coordinator_audit_v01/COMPLETED.json');assert done['passed'] and audit['passed'] and read(RESULT/'EXIT.json')['exit_code']==0
    rr=rows(RESULT/'RULES.csv');people=rows(RESULT/'PEOPLE.csv');pairs=rows(RESULT/'PAIR_SUMMARY.csv');pp=rows(RESULT/'PAIR_PEOPLE.csv');groups=rows(RESULT/'GROUPS.csv');protocol=read(ROOT/'PROTOCOL_V02.json')
    names=sorted({r['clip'] for r in groups});idx={(r['rule'],r['clip']):r for r in groups};delta=[];description=[]
    for group in names:
        for ref in RIGHT:delta.append(dict(target=group,reference=ref,people=idx['C6',group]['people'],delta_r=float(idx['C6',group]['r'])-float(idx[ref,group]['r']),delta_MSE=float(idx['C6',group]['MSE'])-float(idx[ref,group]['MSE'])))
    for ref in RIGHT:
        gp=[r for r in delta if r['reference']==ref];pr=[r for r in pp if r['right']==ref]
        description.append(dict(reference=ref,group_r_positive=sum(r['delta_r']>0 for r in gp),group_r_negative=sum(r['delta_r']<0 for r in gp),group_MSE_worse=sum(r['delta_MSE']>0 for r in gp),person_MSE_worse=sum(float(r['delta_MSE'])>0 for r in pr)))
    pr=[];pm=[]
    for subject in sorted({r['subject'] for r in people}):
        c=next(r for r in people if r['subject']==subject and r['rule']=='C6');lookup={r['right']:r for r in pp if r['subject']==subject}
        pr.append(dict(subject=subject,C6_r=c['r'],**{ref:lookup[ref]['delta_r'] for ref in RIGHT}));pm.append(dict(subject=subject,C6_MSE=c['MSE'],**{ref:lookup[ref]['delta_MSE'] for ref in RIGHT}))
    costsource=PARENT/'shared_c6_external/run01/COST_LEDGER.json';shared=read(costsource)['shared_stages'];oldcostsource=PARENT/'finetuned_internal_audit/run01/COST.json';oldcost=read(oldcostsource)
    oldencoding=[r for r in oldcost['stages'] if r.get('stage')=='FT_phase_encoding_and_raw_bridge' and r.get('phase')=='test_heldout'];assert len(oldencoding)==3
    costs=read(RESULT/'INFERENCE_COSTS.json');current={key:dict(model_records=sum(r['architecture']==key for r in costs),wall_seconds=sum(r['wall_seconds'] for r in costs if r['architecture']==key),CPU_seconds=sum(r['CPU_seconds'] for r in costs if r['architecture']==key)) for key in ['T_READOUT_ONLY','W_NN']}
    ledger=dict(shared_stages=shared,actual_shared_updates=sum(r['actual_updates'] for r in shared),historical_shared_worker_seconds=sum(r['worker_seconds'] for r in shared),old_T_heldout_encoding_and_bridge=oldencoding,old_T_main_windows=sum(r['main_encoder_head_windows'] for r in oldencoding),old_T_extra_bridge_windows=sum(r['extra_encoder_head_windows'] for r in oldencoding),current_stage=current,current_receipt=done,
        sources=[dict(path=str(p.relative_to(BASE)).replace('\\','/'),sha256=sha(p)) for p in [costsource,oldcostsource]],costs_not_equal_compute_or_calendar_wall=True,scientific_arrays_read=0,unmeasured_preprocessing_and_Ccap_cost_not_zero=True)
    assert ledger['actual_shared_updates']==17311865 and ledger['old_T_main_windows']==144357 and ledger['old_T_extra_bridge_windows']==357
    save('COST_LEDGER.json',json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
    family={r['run']:r['source_family'] for r in protocol['rows']};membership=[dict(target=k,family=family[k],people=idx['C6',k]['people']) for k in names]
    report=f'''# D42：固定共享六专家在既有留出人员上的结果

## 1. 结果与边界

同D41的共享T/W权重及固定平均，在原TRAIN/VAL之外13人的75条旧test_heldout记录上，C6人宏r为 **0.172902256463**、MSE为 **0.280699008812**。三条C的r为0.167448159611/0.166182468214/0.166194358230；T3为0.160894432511、W3为0.162971261680。C6对五参考的整体r差全部为正；对三C及W3的MSE降低，但**不胜T3的0.280689218707**，差为+9.79010504e-6。这个微小差值不是显著性或等效性证据，仍应完整保留。

C6对三C的人r正差分别12/12/13人，相对T3与W3各有1人反例；部分目标组的MSE也更差。保留固定C6作为本支持上的相关性性能候选，不说全部指标或所有人都提高。它是一套六专家系统，没有三份独立C6重复；1/2/3/6专家成本不匹配，普通ensemble不是新机制。

**POST-HOC INTERNAL EXPLORATORY。** 这13人相对原426 TRAIN/49 VAL不交叉，但75条记录早已在round01/D7/D10评分，不是新的盲测/独立确认，不等于整个研究未暴露人员或来源。共享系统也不是D39/D40个人C6迁移。原完整运行、预冻独立审计均真实EXIT0，三canonical图已逐张实际查看，整体科研goal仍ACTIVE，未建立独立SOTA或方法新意。

## 2. 人员、目标与物理契约

原75条/13人、9目标文件，1172个完整3840块/4,500,405原有效点，共同record点4,630,357，heldout原完整phase48,119 native192窗、offset/顺序保留。原TRAIN/VAL记录和person交集均空，不因结果重新选人、记录、窗口或支持。先块内原有效点Pearson/MSE→人内所有块平均→13人等权，不改成人内等record、全点pool或目标组等权。

9个目标/故事组并非9个独立source_family：audiobook_14_1/_2共享audiobook_14，合计8family。目标条件表只在本组参与者内先人内块均值再人宏，人数13/12/12/6/6/6/6/7/7；组间有人员重叠，不能当九份独立实验或用组平均替代主宏。

{table(membership,['target','family','people'])}

共享T是原三seed完整FT epoch4+原正仿射/Ccap，W为D27同三initial SELECTED epoch76/76/103；无个人权重、训练、标定或权重/seed/lag搜索。T各3,372,617参数加626,880个固定Ccap数值，W各150,433参数Small适配，原D27没有人口global FT，不代表作者完整S2强链已齐全。局部T/W时间权限最多±190/±124点，原离线预处理仍在，不能称同延迟或在线因果。

本轮用原Sparr64通道/共同支持和TRAIN channel norm，**不套D41外部128→64模板或全record gain**。原数据可为FP64且长于共同长度，沿D29/D30先裁剪common、样本转FP32、再固定TRAIN norm/输出FP32。目标保持原包络尺度，未按heldout重新标准化或校准。共享权重不依赖个人ID，能直接处理这13人，但“能推理”不是已证明新独立泛化。

## 3. 图一：完整12规则与误差取舍

![图一：共享单专家、三C及C6](results/report_v01/01_ALL_TW_C_AND_C6.png)

左为13人宏r，右为MSE，蓝/绿分别T/W，灰为双专家C，橙为六专家C6，虚线仅三C分数均值。六单专家、三C、T3/W3/C6全部展示；没有CI、p值或显著性标记。纵轴从0开始，MSE柱差很小，须读精确表，不能凭像素称完全相等或显著更优。

固定跨架构C均高于其单专家r，两种同架构三seed平均也提高r，但仍低于三条C；C6进一步到0.172902。这个层级支持固定不同专家平均在给定支持上的相关收益，不能把网络、样本、集成数量或训练预算隔离成机制贡献。MSE相对T3略差，完整双指标不支持“C6在所有方面最佳”。先平均波形再评分，三C分数均值不是C6。

{table(rr,['rule','people','r','MSE'])}

同一共享系统在D41已查看外部数据有r0.197087，本轮0.172902，不能直接按绝对r对两个不同数据/输入适配/目标支持排名；D40个人48人结果也不是同训练方式。可描述固定方案在多个已暴露支持的方向，不把它们拼成独立确认或SOTA。

## 4. 图二：全13人配对

![图二：完整人配对反例](results/report_v01/02_PAIRED_PEOPLE.png)

上为C6减三C/T3/W3的人宏r，下为对应MSE差；r正/MSE负是改善。C6对C1024/2026各有1名r下降，对C31415全13为正；对T3和W3各有1名r下降。总体MSE对T3略差且有5人更差，对三C则有3/2/3人MSE反例；相对W3全13人MSE改善。五个参考共享同一个C6、人员和目标组，不能当五个独立实验。

{table(pairs,['right','people','delta_r','delta_MSE','positive_r','negative_r','zero_r'])}

{table(description,['reference','person_MSE_worse','group_r_positive','group_r_negative','group_MSE_worse'])}

即使一项配对13/13人r都为正，也没有据此添加p值、bootstrap、独立seed标准误或继续搜权重。完整65人配对与下方13人表保留负面个体，未作选择性展示。

## 5. 图三：9目标条件组与当前成本

![图三：目标条件组及计算](results/report_v01/03_GROUP_AND_COST.png)

上排各颜色表示C6相对五参考的组内人宏差，x标签列实际人数。对三C和W3的9个组r均正；对T3仅podcast_36为负，合计44/45个r差正。不能把这些依赖组当45个独立阳性证据；其中audiobook14两章共享family且人群重叠。

MSE更不一致：相对C1024在podcast32/33/34变差，相对C2026在podcast35变差，相对C31415在podcast33/36变差，相对T3有5个podcast组变差；相对W3在audiobook14两章变差。后者与全13人的总体MSE相对W3改善不矛盾：组条件支持和每人的全部目标块权重不同，不能互相替代聚合结论。

下左为本次T固定读出/融合逐record累计约4.666秒和新W NN约15.434秒，旧T encoder/head与训练成本为继承；下右1/2/3/6专家数量。两柱不是43.877秒完整科学wall或45.487秒父wait，也不是新record的六专家在线延迟；T缓存复用不能记成未来零T计算。

{table(delta,['target','reference','people','delta_r','delta_MSE'])}

## 6. 源版本、桥接与真实退出

原V01在正式启动前被协调发现静态schema错误：块表写clip、分组筛选却读group，会在收尾KeyError。**V01正式从未启动，不把静态发现写成实际训练失败。** 原input_v01/协议及已通过的0NN接口合成原样保留。V02用实际group_summary按clip筛选，运行与补充mock共用helper；六个数学函数AST同V01，driver/STARTED/COMPLETED统一V02。补充只用模拟blocks核同人多record不等块数、排除其他规则/目标和组人数2/1，真实EXIT0，没有重跑旧归一化/读出合成或真实工程。

正式协议SHA `1ce42d209ec375b54df652b4a8a3827a0d6d4ccdb646fd4fbde94f158971189f`，48依赖、84输入当前size/mtime逐D10旧指纹吻合，非新采stat自称历史证明。旧六FT缓存共997,796,352B只在V01各hash一次，V02用未变stamp复用；D10没有历史gold SHA，所以这些是**当前SHA固定，不是历史gold逐字节比对**。原RAW_FT/CACHE_BRIDGE、完成及历史独立audit也绑定，明确来源与局限。

三T从旧Z/P固定FP64重建144,357 native/225模型-record，全部3516旧块r/MSE先过原绝对1e-12门，maxr/MSE均2.22e-16；然后才构造和运行W。T阶段W槽位NaN不评分，W填齐后全列finite。全14064块没有常量预测；原目标仍有限/非常量，无删块/删人或放宽门。T新增NN0、W225模型-record/3498调用/14,702,775输入sample-times；75 EEG、9目标唯一读取/75view，0fit/校准/个人权重。

原supervisor3564995/UID1012/ticks153593156、worker3564998/UID1012/ticks153593166，自身PREIMPORT核CPU0–3/be77与实际身份/协议相同；科学wall43.876753秒/CPU40.268635秒，真实父Popen.wait45.487488秒，worker/监督均EXIT0。RSS峰2,229,321,728B、CUDA reserved48,234,496B，原4CPU/RSS8GiB/CUDA4GiB/1200秒/根512MiB均未超；上限不是ETA。

12规则14064块/156人/108组/65配对/5摘要及3516旧T桥齐全。七列FP64+bool mask NPY263,949,549B留服务器，Windows只镜像36个显式轻量文件，ZIP1,060,060B，SHA `cf3f1a8fe7515eeb324a3af33866ab16f0c3d11049163ff008e81c0e4abc26b8`，全部CRC/大小/SHA通过，无NPY/PT/NPZ、参数或原信号回传。

## 7. 继承成本、独立复核及下一范围

共享训练与D41是同一套，不新增fit也不能记为零训练成本。原T共享预训练/head/FT与W完整initial合计17,311,865个异阶段更新，各自完整尝试/选点成本保留，不只计选中prefix或称更新等量算力。

{table(shared,['stage','fits','actual_updates','selected_prefix_updates','worker_seconds'])}

另复用的D10 heldout提取/原始FT桥阶段如下，主窗144,357、额外原Decoder桥窗357；stage包含编码及原桥/评分，不是纯GPU吞吐，也不能误用D41外部的45,429窗缓存或把旧提取成本抹掉。原Ccap闭式编码/统计和预处理未重新测量者不填0，完整[COST_LEDGER](COST_LEDGER.json)附原source SHA及当前分账。

{table(oldencoding,['seed','phase','records','main_encoder_head_windows','extra_encoder_head_windows','wall_seconds','CPU_seconds'])}

预冻独立审计worker3565314/UID1012/ticks153600852真实EXIT0，167012检查覆盖全部14064块/156人/八表、150缓存、9原目标及3516旧T桥，最大差4.996e-15、原门不变。首固定块三个T缓存独立代数与三个W有限前向差均0；**0新T NN/0fit，但有3次有限W NN，不是全EEG重放或0NN的审计**。科学wall3.468131秒/CPU4.323155秒、父wait4.008864秒，RSS1,034,534,912B/CUDA27,262,976B，与正式成本分开。真实[数值审阅](COORDINATOR_NUMERIC_REVIEW.md)及[回执](coordinator_audit_v01/COMPLETED.json)保留。

技术与固定候选结果有限制通过，完整旧暴露、当前cache无历史gold、不同时间/计算权限、MSE与个体/组反例均保留。它没有补齐所有强方法或证明新机制。协调在D42结果前记录了D27共享W缺少population global FT的[baseline gap](COORDINATOR_BASELINE_GAP.md)，不能以本轮C6阳性回避该缺口。下一只在原426TRAIN/49VAL上核同三initial的人口FT接口、旧成本与完整缓存内存预算，尚不新fit/不开旧test或外部，不继续融合搜索。整体goal仍ACTIVE。

## 附表A：完整108条目标条件组结果

原CSV字段clip在本轮表示目标/故事组，不代表D41外部输入适配。

{table(groups,['rule','clip','people','r','MSE'])}

## 附表B：全13人C6相关与五配对差

{table(pr,['subject','C6_r',*RIGHT])}

## 附表C：全13人C6 MSE与五配对差

{table(pm,['subject','C6_MSE',*RIGHT])}

完整[块表](results/BLOCKS.csv)、[人表](results/PEOPLE.csv)、[目标表](results/GROUPS.csv)、[人配对](results/PAIR_PEOPLE.csv)、[旧T桥](results/ORIGINAL_T_CHECKS.csv)、[实际成本](results/INFERENCE_COSTS.json)与[真实退出](results/EXIT.json)均保留。人数、组数、块数、seed和五配对不相乘成独立样本数。
'''
    save('REPORT.md',report)
    save('REVIEW.md','''# D42 技术、科学接受与父任务一致性

- **Technical：PASS_WITH_LIMITATIONS。** V01静态分组KeyError在正式前被发现、原件保留且未run；V02实际helper模拟分组通过，完整3516 T桥先过原1e-12门才W225/3498一次推理，真EXIT0。全14064块/156人/108目标组/65配对完整，167012预冻独立检查max4.996e-15、首块3W有限点检与T缓存代数0差，不冒称全EEG或0NN审计。三图实际逐张查看，36轻量文件CRC/SHA通过，科学数组/参数仅2203。
- **Acceptance：PASS_WITH_LIMITATIONS。** 固定共享C6 r.172902256463高于五参考，相对三C r人正12/12/13；MSE不胜T3，个体与目标组反例完整保留。9目标不是9独立family，未知人仅相对原TRAIN/VAL、旧test已暴露，当前缓存SHA不等于历史gold。普通六专家不是同算力、新盲测/SOTA/方法新意，整体goal ACTIVE。
- **Parent consistency：PASS。** PUB-01-S03_SS07公开范围、患者禁令、2203计算及本地轻量边界不变。无新fit/标定/模型/lag或权重搜索、不套外部gain/映射，没打开其他phase/外部数组。后续仅已预定原TRAIN/VAL人口FT实现/成本准备，不并行开新科研或以阴性/阳性改旧test。

REPORT含三图逐图中文说明、12主表/五配对/45组差/108组和全13人两指标反例、精确源/当前与继承成本。完整独立图文终验另由协调绑定，本执行者审阅不冒称其已通读未完成稿。D42结果与原源封存，不把验收等同总体性能/创新目标完成。
''')
    save('NEXT_SCOPE.md','''# D42后续：补共享W人口FT的既有baseline缺口

D42固定12规则已完成，结果保留相关收益与MSE/人/组反例；旧测试封存，不继续融合、gain、lag、seed或lambda搜索，goal仍ACTIVE。不能因C6最高点分数就说强基线链已完整或已达SOTA。

下一仅落实协调在D42结果前写明的COORDINATOR_BASELINE_GAP：同三D27 initial、原426 TRAIN/49 VAL，人口FT代码接口与成本/缓存内存核算，先不新fit、不开旧test或外部。512/hop6/B8每轮4,013,433窗/501,680步，3seed×30轮上界45,151,200步，原点−1/pat5/49人宏r/固定末轮保留，具体实现与实际资源预算据旧记录审定。

不凭推理速度冒称训练ETA，不将初始或个人微调吞吐直接当新人口FT实测；查明原author population阶段/训练目标/调度/dropout与同协议adaptation差异。原TRAIN统计、个人/共享缓存与完整内存/持久化预算、恢复与固定保存边界均据实际源说明，禁止先缩预算成smoke或在未审定前启动优化器。当前授权是实现与metadata预算，正式新fit待协调唯一具体矩阵及源码审阅。
''')
    print('REPORT SHA',sha(ROOT/'REPORT.md'))
if __name__=='__main__':run()
