# D43 full Chinese report from scalar evidence only.
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports/pub_01/s03/incremental_continuity/population_finetuning/run01'
T=R/'results/report_v01'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(n):
    with (T/(n+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def fmt(v):
    if v is None or v=='':return 'NA'
    try:
        f=float(v)
        if f.is_integer() and abs(f)<1e9:return str(int(f))
        return format(f,'.12g')
    except (TypeError,ValueError):return str(v)
def table(items,fields):
    return '| '+' | '.join(label for _,label in fields)+' |\n| '+' | '.join('---' for _ in fields)+' |\n'+''.join('| '+' | '.join(fmt(x.get(k,'')) for k,_ in fields)+' |\n' for x in items)
def main():
    v=load(T/'COMPLETED.json');c=v['ledger']
    text='''# D43：Sea-Wave Small完整群体微调的阴性结果

2026-12-03，PUB-01-S03_SS07。**三个群体fit完整结束且真实退出0；每seed五个完整epoch触发预定patience5，三者均选中−1起点，selected权重SHA与各自原initial相同。本轮没有产生新的性能候选。** 起点/选中均r=0.162819584952，末轮均r=0.152364508955（差−0.0104550759962）；末轮均MSE从0.245618791573降至0.244604390796，但该均值不表示多数人改善，也不替代预定r选点。

实际新增7,525,200更新、15个完整epoch、60,201,495个512点窗、每个EEG与目标各30,823,165,440次采样时刻呈现。未跑满30轮是原早停规则正常收束，不是缩预算smoke、训练故障或事后停止。完整轨迹、末轮反例和投入保留。独立审计已实际PASS_WITH_LIMITATIONS；不冒称全EEG/全中间checkpoint重放、原论文逐项复现或SOTA，研究goal仍ACTIVE。

## 1. 固定问题、数据与实现

D27完成initial与个人FT而明确无population/global FT，因此旧共享W不是论文描述的完整群体阶段。本轮只补这一缺口：同三seed1024/2026/31415的initial SELECTED（epoch76/76/103），原426 TRAIN/70人、49 VAL/49人、TRAIN通道规范和752个3840点块（60秒/64Hz）。不重训initial，不加载个人权重，不改split/lag/窗口，不打开旧test_seen/test_heldout或ds004408外部。VAL人员都在TRAIN中、record相异；这是反复开发的seen-person VAL，不是独立泛化确认。

Small 150433参数、32中间通道、20膨胀层/周期5、249点感受野（左右124），保留作者weight_norm与初始化。训练dropout.65、eval关闭dropout，连续CORE4096/halo124物理推理不变；原Transformer正Hann共同支持mask用于评分，不给W预测加Hann混合，不声称在线因果/同时间权限。

512/hop6/B8、原record排序与顺序批次，record内部建窗，跨record批只拼已有窗、尾批1更新。每轮4,013,433窗/501,680步、24,296,154唯一监督目标坐标；原TRAIN尾部972点因完整窗取整未覆盖，不补padding或改N。AdamW lr1e−5/baseWD.01；原CyclicLRWithRestarts 10/1.2/cosine/min_lr1e−7，epoch-start step，optimizer.step后batch_step。WD乘eta及sqrt(B/(epoch_size*restart_period))，不是固定每步.01。

目标精确沿D27 FT适配：0.8批次MSE+0.2作者负平均Pearson，原分母clip eps1e−5；训练按窗、验证按人宏r，两种加权不同。公开作者树无完整population入口，论文与个人FT代码的loss/hop/epoch/早停不同。本轮是预先冻结的群体适配，不在结果后挑版本声称原法或将阴性归于未检验的单一机制。

## 2. 全矩阵、选点与真实退出

每seed必需−1评价先对原initial逐752块核r/MSE（预设绝对容差均1e−6），实际最大差均0，无额外共享VAL pilot。候选−1及完整epoch0…29；固定49人先块后人宏r严格提高才更新best，相等保留旧点，连续五轮未越best早停，MSE不参与挑点。三个seed在epoch0…4均未越−1，stale1…5，selected恒−1；终态last_completed_epoch4、next_epoch5/step0对应2,508,400更新/seed。

'''
    text+=table(rows('MACRO'),[('seed','seed'),('state','状态'),('epoch','epoch'),('r','49人宏r'),('MSE','49人宏MSE')])
    text+='\n三seed均值（同49人，非三份独立人群）：\n\n'+table(rows('MEAN'),[('state','状态'),('r','r'),('MSE','MSE')])
    text+='''
MINUS1与SELECTED同SHA/同输出，是不同账本角色，不是六个独立模型或三次提升。root COMPLETED/EXIT与SUPERVISOR_EXIT_000均成功；原supervisor3571817及worker3571822/3571823/3572028已退出，UID1012/startticks与各attempts/000真Popen.wait EXIT0一致。只有一次fresh attempt，无恢复、未提交尾段或新增真实工程更新；通用schema的手动恢复成本警示不表示本轮发生过恢复。

## 3. 四张图的完整解读

### 图1：起点、选中与末轮

![图1](results/report_v01/01_INITIAL_SELECTED_FINAL.png)

左为49人宏r，右为同支持MSE，横轴起点−1、selected、末轮epoch4，三seed固定颜色。起点到selected完全水平，是实际回退而非训练提升。三个末轮r都低于起点，1024降最多、31415较少；末轮seed排序反转不改变预定选点。右图1024/2026末轮MSE下降、31415上升，不能把均MSE下降写成三seed全指标提高。连线描述同seed状态，不代表未保存中间权重/参数插值；无显著性标记，不制造额外置信结论。

### 图2：完整VAL轨迹与在线TRAIN目标

![图2](results/report_v01/02_TRAJECTORIES.png)

左含−1及完整五轮VAL r：首轮明显下降，随后总体恢复但从未越起点，与预定patience5相容；五轮尚未走完原10轮首学习率周期，不能称充分收敛或证明更长FT无效。这是原pat5定义的有界结果，不据此事后延长当前run，也不承诺延长必成功。中图MSE并不随r单调改善，31415首轮较低后回升，2026末轮才低于起点。右图只epoch0…4在线TRAIN混合目标，多先降后升、末轮仍低于首轮；这是不断变化权重和dropout下逐批目标按窗数加权的轨迹，**不是固定末轮权重全TRAIN重评分、纯MSE或Adam实际更新方向/泛化机制证据**。没有起点在线目标，所以右图无−1。三panel纵轴指标与尺度不同，不按视觉斜率比较优化力度。

完整18行（3个起点+15轮）：

'''
    text+=table(rows('EPOCHS'),[('seed','seed'),('epoch','epoch'),('updates','累计更新'),('train_objective','在线TRAIN目标'),('r','VAL r'),('MSE','VAL MSE'),('stale','stale'),('selected_epoch','selected')])
    text+='''
### 图3：49人配对及反例

![图3](results/report_v01/03_PAIRED_PEOPLE.png)

横轴固定49人ID，上末轮−起点r（正为改善）、下MSE差（负为改善）。细彩线三seed，粗黑线是每人平均三seed的描述量，不是新波形集成或独立系统。seed间方向多相近但有个体差异，不只取阳性者。三seed r下降人数32/34/31；seed均值仍34/49人r降、15人升。MSE均值总体下降，却32/49人MSE上升、17人下降，少数较大改善可抵消多数较小变差，人数与均值不矛盾。ID连线没有将人当连续生物学轨迹或时间序列。

'''
    text+=table(rows('PAIR_SUMMARY'),[('seed','seed/聚合'),('delta_r','均Δr'),('delta_MSE','均ΔMSE'),('positive_r','r正人数'),('negative_r','r负人数'),('positive_MSE','MSE变差人数'),('negative_MSE','MSE改善人数')])
    text+='''
### 图4：故事异质性与真实成本

![图4](results/report_v01/04_GROUPS_AND_COST.png)

上左/右为五故事的同人宏r/MSE末轮差，人数6/23/4/7/9。audiobook_5_2（23人）及podcast_15（4人）三seed r全负，podcast_30（9人）全正，其余混合；MSE两个audiobook及podcast_15全正、podcast_21/30全负，解释整体MSE与多数人方向不同，但不证明故事机制。**每人只有一条VAL、属于一个story，组间无跨story同人重叠；这里是人与story混杂。** seed复用同人/record，15条件非15次独立验证，不按组挑模型。

下左分开继承initial worker和、新FT worker和、当前queue日历时间，不相加成新实验耗时或GPU active time。下右193.990worker小时是历史匹配个人FT速率乘30轮上限投影，实际34.757小时来自五轮早停；差异主要为监督轮数及运行条件，不宣称加速五倍或低成本性能成功。

'''
    text+=table(rows('GROUP_PAIRS'),[('seed','seed'),('story','story'),('people','人数'),('delta_r','末轮Δr'),('delta_MSE','末轮ΔMSE')])
    text+='\nTRAIN是否包含同source_family的29/20人分层，仅描述，不改主聚合/选点：\n\n'+table(rows('STRATA'),[('seed','seed'),('state','状态'),('stratum','来源层'),('people','人数'),('r','r'),('MSE','MSE')])
    text+='''
## 4. 科学预算、重复呈现、缓存与成本

实际7,525,200更新为45,151,200硬上限1/6；五轮是预定早停的合法完整训练，每轮全426record/尾批保留。每worker完整475record缓存7,080,364,460B，准入第三项前核当前进程全缓存及本attempt100新更新，未用成绩；实际前两项400/300步时准入。峰GPU reserved7,723,810,816B、RSS1,947,185,152B，未超12GiB/8GiB。

'''
    keys=['new_updates','new_epochs','new_train_windows','new_target_and_EEG_presentations_each','new_VAL_passes','new_VAL_calls','new_VAL_input_points','actual_record_views','new_worker_seconds','new_CPU_seconds','new_true_wait_worker_seconds','queue_seconds','checkpoint_cumulative_bytes_written','checkpoint_write_seconds','inherited_initial_updates','inherited_selected_prefix_updates','inherited_initial_worker_seconds','inherited_initial_CPU_seconds','actual_checkpoint_max_bytes','maximum_GPU_reserved','maximum_RSS','root_bytes']
    text+=table([dict(item=k,value=c[k]) for k in keys],[('item','账本项'),('value','实际值/字节或秒')])
    text+='''
当前worker wall和125,124.409秒（34.7568小时）、CPU115,584.635秒，真Popen.wait wall和125,135.006秒略长；queue41,821.214秒（11.6170小时）因并发不等于worker和，也不是GPU纯训练活跃时间。累计CURRENT写26,910,650,693B/耗时1077.040秒，不等于新增占盘：有界文件反复覆盖。report开始前根245,611,875B，不含后续轻量图/ZIP增量；末态CURRENT各7,299,193B，部署/恢复及有界预测bank留2203，manifest指向对应bank，不额外复制预测。

继承三initial真实14,230,800更新/204,459.611 worker秒，选中前缀6,088,800更新不等于实际已消耗全部更新。当前W链合计21,756,000异阶段更新、329,584.020 worker秒约91.5511小时，B32/320与B8/512不能当等量计算。预处理/规范与未计历史杂项不冒称零，不计个人T/W训练为当前共享链，也不因selected回退抹去本轮负结果研究成本。

## 5. 故障、恢复边界与独立核验

三个正式fit均一次fresh attempt000成功，无恢复/重训/真实工程更新、未提交尾步实际0。通用恢复仅同CURRENT/协议、原进程真退后显式发起并保存未知尾段范围，本轮未触发；next_epoch与last_completed分开。实际新几何下下一步神经轨迹未在本轮重新实测，不能以纯scheduler/RNG或旧W恢复证据替代。

准备失败原件保留：input_v01的prepare缩进错误在解析期退出1、0数据/NN；input_v02纯测试误先load已调度Adam再构造scheduler，原base_weight_decays门正确拒绝。input_v03仅修测试次序，全501681步表/两轮1,003,360次batch_step、6恢复边界、原子保存/RNG和模拟跨record尾批PASS，无optimizer更新。input_v04最后仅加当前progress/STARTED身份+本attempt100更新准入、同process真EXIT0的COMPLETED跳过保护，8纯metadata正反例通过，train/synthetic字节未改，无额外真实工程或重跑整套pure。旧46c40fba与最终7e82aff6分别保留。

协调预冻审计真实PASS/EXIT0：worker3641572/UID1012/startticks158053304，51,338checks，最大2.220446e−16；全4512 selected/final块、294人、2256起点原块、三CURRENT/Adam/scheduler/RNG/严格−1选点覆盖。固定首VAL记录三selected与三final共六NN、25,320输入点，波形差全0，0optimizer/校准；**不是全EEG重放、全中间权重重放或独立重训**。科学3.913876秒/CPU4.312635秒、外层真wait4.405730秒。本报告纯标量处理不重复这些NN，具体[数值审阅](COORDINATOR_NUMERIC_REVIEW.md)及协调回执另存；全文/图文终验须实际通读后另绑定，不能提前声称。

## 6. 科学结论与后续边界

在冻结原TRAIN/VAL、原FT适配、30轮上限/pat5下，群体FT未超过自身initial r，selected精确回退，无新性能候选。末轮三seed r全降，MSE取舍和人/story反例完整；不以均MSE改善或部分podcast阳性声称超强基线。补齐明确群体阶段缺口有助于完整描述固定共享基线，不将旧C6普通集成改写成创新/SOTA。

首轮下降后恢复可能涉及目标/正则/优化动态，但在线目标和VAL不构成机制证明；未测试其他dropout/lr/早停，不能证明所有群体FT无效。预定五轮早停可能截断更长轨迹，本轮不因阴性追改预算。反复开发VAL、训练窗与验证人权重不同、时间权限及作者入口缺失均限制外推，无新test/外部/盲测结论。目标未完成；继续本轮图文验收/归档，下一唯一科学范围据完整证据另定，当前不追加fit/调参/校准。

## 7. 完整逐人附表与文件入口

每人先平均三seed的描述量，不是波形集成：

'''
    fields=[('subject','人'),('story','story'),('initial_r','起点r'),('final_r','末轮r'),('delta_r','Δr'),('initial_MSE','起点MSE'),('final_MSE','末轮MSE'),('delta_MSE','ΔMSE')]
    text+=table(rows('PAIR_PEOPLE_MEAN'),fields)
    text+='\n全部147个seed×人的配对，不筛正例：\n\n'+table(rows('PAIR_PEOPLE'),[('seed','seed')]+fields)
    text+='''
全部6768角色块/441人行/45故事/18分层与18轨迹CSV保留在[结果索引](results/report_v01/COMPLETED.json)；[成本](results/report_v01/COST_LEDGER.json)、[身份与原桥](results/report_v01/IDENTITY_EXIT_BASELINE.json)、[服务器资产路径](results/report_v01/SERVER_ONLY_ASSETS.json)、[正式协议](PROTOCOL_V02.json)、[计划](PLAN.md)、[纯检查真退出](SYNTHETIC_V02_EXIT.json)、[driver守护反例](GUARD_AMENDMENT_CHECK.json)均可追溯。权重、规范、预测/目标数组仅在2203，无载荷回传或进Git。
'''
    (R/'REPORT.md').write_text(text,encoding='utf-8')
    (R/'REVIEW.md').write_text('''# D43 执行复核与验收

2026-12-03。Technical PASS / Acceptance PASS_WITH_LIMITATIONS（性能NO_GO）/ Parent consistency PASS。三固定fit完整，patient FORBIDDEN，未扩大范围/读旧test或外部，goal ACTIVE。

## 技术与实际证据

completion gate核root COMPLETED/EXIT及supervisor所有真worker wait，三个attempt000 EXIT0与自身PID/UID/ticks一致、原进程退出；最终协议7e82aff6、三initial和必需−1桥保持。每seed5完整轮/2,508,400步、终态next_epoch5/step0、last_completed4、stale5、selected−1；所选SHA精确同原initial。

post只读已存JSON/表，在2203生成9状态/6768块/441人/45故事/18分层/18轨迹/147配对及49人平均，0EEG/权重/cache解码/NN/优化。81项白名单ZIP CRC/逐文件大小SHA通过，无PT/NPY/NPZ、规范或可部署参数。四canonical逐张实看，legend/轴/零线可读，图2第三panel没有起点且为在线混合目标，不能当固定权重TRAIN重评分。

## 独立审计范围

协调预冻真实EXIT0：51,338checks/max2.220446e−16，全4512 selected/final块/294人、2256原块、CURRENT/Adam/scheduler/RNG与选点计数；六个预定有限NN/25,320输入点差0，0更新/校准。科学3.913876s/CPU4.312635s，外层4.405730s。不是全EEG或全中间checkpoint重放，数值PASS不是性能达标；新正式恢复未发生，不能把纯检查或旧W证据称新完整网络恢复轨迹实测。

## 科学限制与成本

selected无改善，末轮均r下降.0104551，均MSE下降.00101440但seed31415上升、三seed平均32/49人MSE变差。保留原r选点、不按人或story筛阳性。五story人员集合不重叠，人与内容混杂；同49人复用seed不是独立人群。共享FT/个人适配/六专家成本不同，不按r直接做论文SOTA排名。作者无完整群体入口及loss/hop适配已披露，阴性不否定所有群体方法。

新7,525,200步/34.7568worker-h/11.6170queue-h真实；193.990h只是30轮上限投影，不是加速基准。继承14,230,800步/56.7943worker-h，累计26.91GB CURRENT IO不是持久占盘。两次准备失败及最后纯guard订正均保留，0真实pilot/工程更新，正式无失败/自动重试。封存原源/结果，不追改超参数或开旧测试。全文/四图交协调实际终验后绑定，完整归档纳入实际终验；此处不提前冒称全文终验完成。
''',encoding='utf-8')
    (R/'NEXT_SCOPE.md').write_text('''# D43后续范围

D43三seed群体FT已完整结束、独立数值审计PASS，四图和全文已落盘待协调终验。三项五轮pat5全回退−1，selected即原initial，无新性能候选。保留强固定C6等旧结果及适配/专家数/反复开发暴露限制，不扩epoch/lr/loss/lag/融合权重网格。

当前继续图文验收、精确提交与zongjie绑定归档，0额外NN/fit/校准，旧test/外部关闭。准备失败、原协议、正式真实退出与全部成本保留；完成本轮不等于SS07或研究goal完成。

下一已授权的单一路线是直接训练长窗口原始EEG表征与联合声学监督的紧凑接口核查：仅核原426TRAIN/49VAL对应既有原音频及对齐metadata，25ms Hann/128Hz→64Hz、10-band Slaney0–5kHz功率Mel/no-log的可行坐标/字节，以及30s/15s-hop TRAIN与30s无重叠部署预算。当前仅0数组/0NN/0fit元数据和源码，不生成Mel、不新预处理、工程或训练，不读旧test/外部。最多两角色（envelope-only/joint-envelope+Mel）×三seed只是待定上限，结构/规范/正式矩阵由协调后续一次冻结；不冒称SHINE官方复现。此授权替代此前尚无nextscope的历史准备表述，不等于允许立即新fit；本轮归档照常完成。
''',encoding='utf-8')
    for n in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md']:print(n,hashlib.sha256((R/n).read_bytes()).hexdigest())
if __name__=='__main__':main()
