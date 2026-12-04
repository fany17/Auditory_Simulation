"""Format completed lightweight D49 scalars into full Chinese text; local no payload I/O."""
import csv
import hashlib
import json
from pathlib import Path

R=Path(__file__).resolve().parents[1]/'reports/pub_01/s03/incremental_continuity/knowledge_transfer/run01';O=R/'report_v01'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def csvread(n):
    with (O/n).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def table(rows,keys,labels=None):
    keys=list(keys);out=['| '+' | '.join(labels or keys)+' |','|'+'|'.join(['---']*len(keys))+'|']
    for r in rows:out.append('| '+' | '.join(str(r.get(k,'')) if r.get(k) is not None else 'NA' for k in keys)+' |')
    return '\n'.join(out)
def f(x):return f'{float(x):.12f}'
def main():
    s=read(O/'SUMMARY.json');cost=read(O/'COST_LEDGER.json');inherited=read(O/'INHERITED_COST.json');diag=read(O/'FIGURE_DIAGNOSTICS.json');rules=csvread('RULES.csv');pairs=csvread('PAIR_SUMMARY.csv');stories=csvread('PAIR_STORIES.csv');people=csvread('PAIR_PEOPLE.csv');hist=csvread('HISTORY.csv');ri={x['rule']:x for x in rules};pi={(x['left'],x['right']):x for x in pairs}
    fits=cost['new_six_students'];brief=[]
    for x in fits:
        key=x['role']+str(x['seed']);brief.append(dict(role=x['role'],seed=x['seed'],selected_epoch=x['selected_epoch'],selected_r=f(x['selected_r']),selected_raw_MSE=f(x['selected_raw_MSE']),selected_calibrated_MSE=f(x['selected_calibrated_MSE']),final_r=f(x['final_r']),final_raw_MSE=f(x['final_raw_MSE']),updates=x['updates'],epochs=x['epochs'],wall_seconds=x['wall_seconds']))
    canonical=['01_MATCHED_AND_ENSEMBLE.png','02_ALL_TRAJECTORIES.png','03_ONLINE_LOSSES.png','04_PEOPLE_AND_STORIES_V02.png','05_COST_AND_DEPLOYMENT.png']
    (R/'CANONICAL_FIGURES.json').write_text(json.dumps(dict(figures=[dict(path='report_v01/'+n,sha256=hashlib.sha256((O/n).read_bytes()).hexdigest()) for n in canonical],preserved_noncanonical=['04_PEOPLE_AND_STORIES.png'],all_five_actually_viewed=True),indent=2)+'\n',encoding='utf-8')
    main_rules=[ri[n] for n in ['E1024','G1024','D1024','E2026','G2026','D2026','E31415','G31415','D31415','T3','W3','E3','C6','ETW9','G3','D3']]
    report='''# D49：固定九专家到单 L_E 的知识转移——完整结果

2026-12-04；PUB-01-S03_SS07。状态：六项正式训练、一次教师准备和完成门控标量交付均已完成；最终独立审计的真实状态另见第7节。当前没有启动任何后续训练、比例搜索或旧测试/外部评价。患者数据 FORBIDDEN，科学载荷仍仅2203。

## 1. 结果与关键依据

固定蒸馏 D 相对匹配的真实目标 MSE 控制 G，在三个seed的**选中并经各自TRAIN正仿射后的** r 都略高，但 MSE 都更差。三seed波形均值 D3 的 r=0.208436398441、MSE=0.238397772127；G3 为0.207527727471/0.236663939155。因此 D3−G3 为 Δr=+0.000908670970、ΔMSE=+0.001733832972，不能写成双指标蒸馏获益。D3 的 r 还低于原同架构 PCC-only E3=0.210276517145 和固定九专家 ETW9=0.211366359762。本轮没有形成替代强系统的性能候选或 SOTA 结论。

这不是把控制 G 与教师在不同输入上比较。G/D 使用原426 TRAIN、49 VAL、同628131参数 L_E、同随机初始化、原30秒/hop15秒/B8排列、同60完整轮及相同选点。G 增加真实目标MSE；D 用冻结的一半真实目标、一半固定教师软标签替换该辅助项，原三头PCC不变。原D44 PCC-only三seed在同结构/初始化/原序/预算/部署/选点定义下复用；没有为阴性延长epoch或改lambda。

|固定角色|训练目标|模型与选点|
|---|---|---|
|E（历史PCC-only控制）|L_P=fused+.1local+.1context 的平滑PCC损失|原D44三seed，选中checkpoint与原TRAIN尺度|
|G|L_P+.1 MSE(fused,y)|本轮三seed，固定共同mask、原norm；各自一次TRAIN正仿射|
|D|L_P+.1[.5 MSE(fused,y)+.5 MSE(fused,q)]|本轮三seed，其他与G完全一致；q=(T3+W3+E3)/3|

MSE辅助项是在原envelope TRAIN norm坐标中、每批所有合法点总体平均；原PCC仍使用完整1920点。G不读取q数值。表中的每个三seed系统是一个固定波形集成，不能当作三个独立重复。E/G/D单seed行均为选中calibrated fused物理指标，参考T/W也为原物理尺度；完整raw三头selected/final另外保留。

'''+table(main_rules,['rule','r','MSE','people','blocks'])+'''

原目标中的“强C6/K”历史还包括个人适配版本，与本轮共享系统训练方式不同。本轮 C6=0.194976561946 是同共享T/W参考，不能冒充个人 C6=0.239610235008，也不能将本轮对共享C6的提升直接说成超过已有最佳个人系统。普通蒸馏、固定均值及反复开发VAL均不构成方法创新或独立泛化证据。

## 2. 输入、教师与原法控制

原TRAIN有426记录/70人/24297126个common点；VAL49记录/49人，原752完整物理块及2887631有效评分点不变。只读取原TRAIN/VAL；本轮无Mel目标生成/读取、无旧seen/heldout/ds004408评价，也没有新下载或个人模型映射。

T复用D8同FT的三份train/val latent和P，原TRAIN共252454个192/hop96 native窗口。其phase顺序与学生不同，按record键映射各自offset，保留学生原426顺序；不是直接按数组位置相加。固定Ccap的前4窗保留calibrated-P fallback，正Hann融合后合法支持为每record [1,((N−192)//96)×96+191)。E复用原D44 selected TRAIN fused FP64值：已逆envelope norm、尚未affine，每seed只施加原a/b一次。W使用与旧D43 selected−1完全同字节的三个共享initial，原FP32连续CORE4096/halo124，仅一次TRAIN推理。

全部7520个既有VAL参考块先桥接，T/W/E各三seed及E3的 r/MSE误差均0；之后才发生新W前向。W新推理1278 model-record、18528调用、77165193输入时点，T/E教师新NN都是0。按record流式累加，只落一份FP64 q和bool mask；无三seed T/W完整中间波形副本。q全点有限，无效点占位0但mask=false，从辅助损失与教师有效统计中排除。每record合法支持共24275628点；学生每轮辅助有效呈现47396664，原PCC呈现47397120，不能因少456次端点呈现改PCC支持。

教师是同TRAIN已拟合、且曾用旧VAL选点的in-sample教师，非OOF。T/W halo可越出学生crop，E的全局1920瓦片与学生960-hop半移锚点也不总相同；q可依赖当前学生输入之外的EEG，因此不能预设单窗学生能逐点精确复现教师。该差异是本轮离线软监督的权限限制，未事后改变教师/窗口来消除。

新G/D从原model.make(L_E,seed)随机初始化，未从教师selected微调。三seed初始hash与原D44完全一致；SeedSequence([seed,44,epoch])无放回排列、模型/dropout随机流、FP32/无AMP、TF32关闭和原AdamW3e−4/WD.01/clip5/ReduceLROnPlateau均保持。W教师沿原matmul TF32=false/cuDNN TF32=true，不能把学生flags误套教师。每项60轮、185160更新，选epoch0…59最早严格最高49人宏r，无−1/早停/恢复或重试。

六selected各额外一次全426 TRAIN true-tail部署并拟合全局正OLS；六项均成功，无VAL/person/story标定。六份FP64 TRAIN原预测仅服务器保存，独立审核可0NN重算OLS。末轮未另拟尺度。因此selected calibrated、selected raw与final raw是不同视图，不能把已选尺度套作新的末轮最优标定。

## 3. 图1：匹配控制与固定系统

![匹配控制和固定系统](report_v01/01_MATCHED_AND_ENSEMBLE.png)

上排按seed展示选中calibrated fused的r/MSE，灰E、蓝G、橙D。D相对G的r三seed均升，MSE三seed均差；但相对原PCC-only E，D1024的r下降、D2026/31415上升，不能把“相对G一致”改写为“相对所有同架构控制一致”。G/D较E的calibrated MSE均低，这说明增加幅值监督的控制本身就解释了重要MSE收益；仅D较E MSE变好不足以归因教师知识。

下排是同49人/752块的共享固定T3/W3/E3/C6/ETW9/G3/D3。G3/D3均优于共享T3/W3/C6双指标；但r均低于E3和ETW9。D3相对G3只有r小幅增益、MSE退步，且对两指标没有统一优势。成员数3/6/9与架构不同，图不是等FLOPs或等延迟实验。柱图不提供显著性或不确定区间；三seed在同一VAL上选点，不是三个新验证集。

## 4. 图2：完整轨迹、早期峰值与尺度

![六十轮完整轨迹](report_v01/02_ALL_TRAJECTORIES.png)

三列为三个seed，上排raw fused宏r，下排未重新仿射的raw物理MSE。新G/D的选中epoch都是8/7/7；原E为8/10/9。各角色早期r上升后回落，后期平台低于早期选点；全部60轮仍按规定执行，不能把末轮当性能最优，也不能因阴性事后延长。各seed子图轴范围不同，比较幅度以全表数值为准。

原PCC-only E的后期raw MSE较大，而G/D维持在更小范围。PCC对正仿射尺度不敏感，这与幅值监督控制住输出尺度的解释相容；但图本身没有隔离所有优化路径因素，不证明唯一机制。原E selected也有一次合法TRAIN尺度，主图1比较的是calibrated值，而不是拿E的巨大末轮raw MSE直接夸大新方法收益。D1024的selected raw MSE=0.238352861019，应用其TRAIN仿射后为0.241010073123，后者反而更差；这进一步说明全局TRAIN标定不保证VAL MSE下降。“D三seed MSE较G差”在本报告特指主比较的selected calibrated视图，非所有raw状态。

'''+table(brief,['role','seed','selected_epoch','selected_r','selected_raw_MSE','selected_calibrated_MSE','final_r','final_raw_MSE','updates','epochs'])+'''

local/context是共同训练网络的分支，不是独立训练短窗控制。原local理论RF2041点已接近/覆盖整个1920点输入，故任何分支差异都不能单独证明连续历史或长记忆的因果贡献。完整selected/final三头及selected校准fused共42个新评分视图列在附录A。

## 5. 图3：在线目标下降不等于泛化提升

![在线训练损失](report_v01/03_ONLINE_LOSSES.png)

三列按seed；上排在线总loss、中排原PCC、下排归一化的真实/教师MSE。总loss、PCC和true MSE随更新总体下降并进入平台，但teacher MSE先下降后上升，再进入平台；不能把它们概括为全部下降。VAL r在早峰后下降。D的teacher MSE远低于其true MSE，并不说明教师更接近真实目标：本轮未测量教师与y的平滑性/方差差异；教师可能更平滑或方差较小只是相容假说，不是本轮已证明的因果原因。两个误差的被拟合对象不同。D的总loss数值更低也不能作为胜过G的证据，因为两者目标定义不同。

train_objective和train_PCC按每批窗数加权；true/teacher MSE日志按每批mask有效点数加权。虽然每一步的目标恒等式严格成立，这些不同权重的epoch在线均值不能机械相加得到同一个总体目标；它们还经过整个epoch不断变化的模型权重，非某一冻结checkpoint的完整TRAIN重评分。固定共享lambda不等于梯度等范数，本轮没有逐梯度任务冲突或最优alpha证据，也未据曲线继续搜比例。

## 6. 图4：全部人和story反例

![逐人及story差异](report_v01/04_PEOPLE_AND_STORIES_V02.png)

上排保留全部49人，蓝D3−G3，红D3−ETW9；左为Δr、右为ΔMSE，正Δr/负ΔMSE优先。D3−G3只有26人r正、23人负，MSE24人下降、25人上升；D3−ETW9仅20人r正、29人负，MSE25人下降、24人上升。不能从平均Δr约0.00091推论普遍人员受益。

下排保留全部五story。D3−G3在audiobook_5_2的组Δr为−0.001707596624；podcast_21/30虽然组Δr为正，组ΔMSE却分别+0.021663020884/+0.008325377315。D3相对teacher只有audiobook_13_2组Δr为正，其他四组均负；其MSE在audiobook_13_2、audiobook_5_2和podcast_15更差。这里负的是相对参考的组Δr，不一定是绝对相关为负。

这49人各自只有一条本轮VAL记录、各属一个story，人数6/23/4/7/9；是人员与story混杂，不是同一人跨五story的配对证据。五story也不构成五个独立复制实验。保留原人数、同支持配对和全部个人反例，不做事后删除或只选改善故事。图4 V02仅把右下legend移到空白，原图V01保留，数字不重算。附录C全160条story配对，附录E保留D3−G3/teacher全部49人。

## 7. 实际运行、审计及失败保留

原supervisor3696989与六worker均正常完成，六fit、finalize和root真实退出0。总360完整轮、1110960更新；六项辅助有效呈现17062799040，原PCC目标呈现17062963200。原7520桥先于所有新W；一次teacher自身science122.557881秒、真实父wait126.353540秒。新源pure与一次SHA准入通过后才正式运行；本轮0新增真实工程更新。

独立数值审计的原V01在完成其限定teacher6W和学生6B8、全保存结果/OLS等路径后，末尾使用G_3SEED名称取published结果而KeyError，真实EXIT1保留。它不是生产退出失败，也不能改写为V01 EXIT0。V02只修G3/D3及对应METRICS名，删除已经发生的12个限定forward片段，按原数值门做0新NN续核。V01控制流能证明12次门已执行通过，但失败前没有持久化其最大NN误差，正文不虚构该最大值。最终共同证据验收为PASS_WITH_LIMITATIONS。V02 worker3718598/UID1012/startticks161904372真实Popen.EXIT0，父wait16.506467552秒、科学段16.045188407秒/CPU33.151955159秒、RSS1668149248B/CUDA0。全部253411检查，score最大3.330669074e−16；矩/OLS最大1.920852810e−9通过原1e−9+1e−10×|reference|门，不能说所有矩差小于纯绝对1e−9。完整核q/mask身份/支持、六状态/Adam/RNG/360选点及全保存评分、六TRAIN预测双遍OLS和两ensemble；V02新NN为0，V01已发生的12限定NN不重做。V01完整检查总数与NN最大误差缺失，不把两次未知检查数相加。V02是结果后针对确定接口错误修复，不称其本身结果前冻结。见[协调数值审阅](COORDINATOR_NUMERIC_REVIEW.md)、[V01失败](coordinator_audit_v01/FAILURE.json)、[V01真实退出](coordinator_audit_v01/EXIT.json)、[V02完成](coordinator_audit_v02/COMPLETED.json)和[V02真实退出](coordinator_audit_v02/EXIT.json)；V02 COMPLETED SHA b023970881520f339410c1ad651fca9413c957ede355a8264babf63bb4d30d15。

本轮标量后处理REPORT worker3717455真实Popen EXIT0，0.514496秒；0科学数组/权重读取、0新NN/OLS。480轻量白名单文件ZIP逐SHA/CRC一致；本地只保存结构化标量、原源/协议/日志、静态汇总图和报告。q、权重、target/norm/affine数值和全部预测张量仍仅2203。技术审计范围和最终图文审阅另由协调负责，本报告不把有限EEG点检说成全teacher/student重放。

## 8. 图5：新增与继承成本

![当前成本及部署](report_v01/05_COST_AND_DEPLOYMENT.png)

左上是六个worker实测训练wall，包含各自selected TRAIN预测/OLS；不是父队列等待或纯GPU kernel时长。新增六fit累计workerwall21497.395127秒（5.971499小时）、CPU18128.670018秒；选中TRAIN标定合计60.215216秒已经计入，不能再加一次。原两并发队列总10989.112895秒（含teacher/finalize/调度），不等于workerwall之和。

右上调用几何：新W教师18528次、学生VAL76320次、六selected TRAIN10662次。学生VAL总561600个1920窗/1078272000输入时点；selected TRAIN77370窗/148550400输入时点。它们架构/shape不同，不能直接换算同FLOPs或部署加速比；本轮没测单模型对九专家的真实部署延迟。左下GPU/RSS实测均在各worker12/8GiB边界内；teacher峰RSS7254700032B、GPU reserved50331648B另计。

教师q+mask仅218674390B；完整持久化/原子峰预测3576180754B，实际launch按64GiB+forecast准入，运行持续64GiB储备。4GiB根cap不是预先保留4GiB；metadata只有约312MB新增余量，旧资产始终不复制、不删除或搬走。最终保存的各model、CURRENT、四VAL bank、TRAIN原预测与两固定ensemble均属于冻结预算，不静默加完整T/W波形或重复TRAIN副本。

继承的共享T预训练/读出/FT有3081065实际更新/29455.976895 worker秒；共享Winitial有14230800实际更新/204459.610852 worker秒；三个原E有555480更新/10233.395502 worker秒。E教师与PCC-only控制是同一批原fit，不能双计。T闭式Ccap拟合/编码、数据处理和旧缓存的全部耗时没有在这些数里测齐，不能把三项相加称端到端完整总成本；这些不完整项明确保留。D44完整E/EM六fit原campaign还有阴性EM和4个工程更新的历史成本，与本轮实际消费的三个E分开列。

'''+table([dict(stage=x['stage'],updates=x['actual_updates'],worker_seconds=x['worker_seconds'],scope=x['scope']) for x in inherited['inherited_TW_shared']['inherited_stages']],['stage','updates','worker_seconds','scope'])+'''

完整机器账本：[本轮COST_LEDGER](report_v01/COST_LEDGER.json)、[继承INHERITED_COST](report_v01/INHERITED_COST.json)、[teacher逐record成本](TEACHER_INFERENCE_COSTS.json)。模型数从九降到单个学生或三个学生集成只是部署结构改变，不保证质量不损失、同算力优势或研究创新。

## 9. 验收与不外推的范围

本轮技术矩阵完整，科学性能结论是有限阴性/权衡：D相对G的selected校准r小升而MSE一致退步；D3/G3未超过同架构E3或teacher的r。支持“真目标幅值监督本身影响MSE”，不支持“已经成功无损压缩强系统”或“教师知识带来稳定双指标优势”。也不能由这一固定lambda/架构阴性排除所有知识转移，但本轮不会继续搜lambda/温度/teacher/epoch。

验证集反复用于架构/预算/选点开发，全部POST-HOC INTERNAL EXPLORATORY。普通集成/蒸馏、有限独立技术核验不构成新盲测、机制或SOTA。真实音频/EEG物理同步没有在本轮重新建立；保持原预处理/坐标不等于新的同步证明。只完成本轮，不代表总目标完成。后续矩阵需协调依据本轮全证据另定，当前无新运行授权。

## 10. 完整轻量索引

58评分视图=6fit×2状态×3头的36项+六selected校准fused+九旧单专家/控制+五固定参考+两个固定新集成。它们是同一底层预测的不同视图，非58次独立验证。八张CSV包括43616块、2842人、58宏、290story、1568个人配对/32宏配对/160story配对和360epoch。完整表均不筛阳性、无校准失败省略；六项标定本轮全部合法。

- [全部块](report_v01/BLOCKS.csv)、[全部人](report_v01/PEOPLE.csv)、[58宏](report_v01/RULES.csv)、[290story](report_v01/STORIES.csv)。
- [1568个人配对](report_v01/PAIR_PEOPLE.csv)、[32宏配对](report_v01/PAIR_SUMMARY.csv)、[160story配对](report_v01/PAIR_STORIES.csv)、[360逐轮](report_v01/HISTORY.csv)。
- [运行协议](PROTOCOL_V01.json)、[原源冻结](SOURCE_FREEZE_V01.json)、[教师manifest](TEACHER_MANIFEST.json)、[7520桥](REFERENCE_BRIDGE.csv)、[原六fit完整结果](COMPLETED.json)。
- [原父队列真实终态](SUPERVISOR_EXIT.json)、[finalize真实退出](FINALIZE_EXIT.json)、[后处理真实退出](REPORT_EXIT_V01.json)、[轻量镜像](RESULT_MIRROR_V01.json)。

## 附录A：58个完整评分视图

原CSV字符串直接抄录；rule名称中的SELECTED/FINAL均raw物理三头，单独G/D数字名为selected校准fused。E数字名为旧PCC-only选中校准fused；不是新fit。

'''+table(rules,['rule','available','r','MSE','people','blocks'])+'''

## 附录B：32项完整主配对

Δ均为left−right；r正/MSE负更好。人数是同49人上的符号计数，不是显著性检验。

'''+table(pairs,['left','right','delta_r','delta_MSE','positive_r','negative_r','MSE_better','MSE_worse'])+'''

## 附录C：全部160项story配对

'''+table(stories,['left','right','story','people','delta_r','delta_MSE'])+'''

## 附录D：六fit完整终态与成本

'''+table(brief,['role','seed','selected_epoch','selected_r','selected_raw_MSE','selected_calibrated_MSE','final_r','final_raw_MSE','updates','epochs','wall_seconds'])+'''

## 附录E：两项主要配对的全部49人

'''
    merged=[]
    for subject in sorted({x['subject'] for x in people}):
        a=next(x for x in people if x['left']=='D3' and x['right']=='G3' and x['subject']==subject);b=next(x for x in people if x['left']=='D3' and x['right']=='ETW9' and x['subject']==subject)
        merged.append(dict(subject=subject,D3_G3_delta_r=a['delta_r'],D3_G3_delta_MSE=a['delta_MSE'],D3_teacher_delta_r=b['delta_r'],D3_teacher_delta_MSE=b['delta_MSE']))
    report+=table(merged,['subject','D3_G3_delta_r','D3_G3_delta_MSE','D3_teacher_delta_r','D3_teacher_delta_MSE'])+'''

## 附录F：360轮完整在线与验证轨迹

各列保持原CSV，teacherMSE空项为G不消费q；不将不同权重的epoch日志合并为静态loss。

'''+table(hist,['role','seed','epoch','updates','train_objective','train_PCC','train_true_MSE','train_teacher_MSE','auxiliary_valid_points','lr_used','lr_next','VAL_r','VAL_MSE','selected_epoch'])+'\n'
    (R/'REPORT.md').write_text(report,encoding='utf-8',newline='\n')
    review='''# D49 REVIEW

2026-12-04；PUB-01-S03_SS07。执行者技术收束完成；最终图文独立终验待协调实际绑定。当前生产矩阵无后续扩展。

## Technical validation

原六fit各60完整轮/185160更新、6worker真实Popen.EXIT0；root COMPLETED/EXIT0、FINALIZE_EXIT0、SUPERVISOR_EXIT成功均保留。一次teacher426记录/18528 W调用/77165193输入点，0T/E新NN；7520块先桥最大差0。88源/小资产、30payload一次SHA/521原TRAIN/VAL stamp及纯合成证据已提交。

原模型/初始化/RNG/采样/规范和原PCC保持，G/D只新增固定mask MSE，G不加载q值。辅助有效点2843799840/fit、合计17062799040；完整PCC呈现17062963200。六项正TRAIN OLS成功，无VAL尺度拟合；selected/final三头raw36项、selected校准fused6项，加旧九控制/五参考/两ensemble，完整58视图而非独立58次验证。

标量后处理trueEXIT0，0数组/NN/OLS；480轻量白名单逐SHA/CRC镜像，所有科学payload仅2203。八CSV全量保留，附录A/B/C/D/E/F分别58/32/160/6/49/360行；五canonical图已执行者逐张实际查看，图4V02只是legend布局，V01保留。

train_objective/trainPCC是按窗数加权的在线batch均值；两项MSE日志按mask有效点加权，不能机械合并epoch均值称静态目标。同一个batch的代数目标与梯度已由必要pure和协调独立CPU案例核验；不是每轮完整梯度重放。

独立audit原V01真实EXIT1，是末尾G_3SEED/G3名适配；原失败/源留存。V01限定6W+6B8已按原控制流通过门但最大误差未持久化，不虚构max。V02原门0新NN续核已真实EXIT0（3718598/t161904372），253411检查，scoremax3.330669074e−16、momentmax1.920852810e−9在原abs+rel门内。共同证据PASS_WITH_LIMITATIONS；不把V01改写成EXIT0，不额外重放12NN或重拟部署OLS，不虚构未知NN最大值/V01计数。实际范围和失败见COORDINATOR_NUMERIC_REVIEW与coordinator_audit_v01/v02。

## Acceptance validation

科学性能 NO_GO。D相对G在选中calibrated fused三seed均r小升而MSE均差；D3−G3 r+.000908670970/MSE+.001733832972，r仍低E3和teacher。D3−G3人r26正23负、MSE25人更差；story与人混杂、旧VAL反复开发，普通蒸馏不构成SOTA/新机制或独立泛化。报告保留raw/calibrated差异，未把所有状态说成同方向。全部60轮执行且完整末轮给出，没有阴性自动延长。

## Parent consistency

本轮仅原PUB-01-S03_SS07公共TRAIN/VAL、0患者/旧test/外部/新数据下载。自写SHINE-inspired L_E并非官方代码复现；普通知识转移不是创新声明。性能/机制/创新总目标ACTIVE；只完成本轮不完成父节点。后续只允许完整图文审阅与绑定归档，科学下一矩阵由协调另定。
'''
    (R/'REVIEW.md').write_text(review,encoding='utf-8',newline='\n')
    nxt='''# D49 NEXT_SCOPE

2026-12-04。本轮六fit、teacher与固定参考已完整结束。当前只收束原结果/失败/成本/图文和zongjie；下一科学矩阵尚未授权，不自动继续lambda/teacher/temperature/epoch、个人适配或旧test/外部评价。

## 已确定的证据

幅值控制G已带来实际数值尺度差异，D相对G只有很小r收益且calibrated MSE三seed均差；两个三seed学生r均未胜原E3/固定ETW9。不能绕过G而用D对旧PCC的MSE阳性声称知识成功迁移。D3的r与teacher差距和新增5.97worker-h成本均需保留；更少成员未实测等FLOPs/延迟。

## 只能提出的解释，非新运行

教师软标签与真实y的方差/尺度、额外crop外上下文以及原固定辅助权重，都可能影响可压缩性与双指标权衡；本轮没有把这些因素拆开，不能据阴性把其中一个认定唯一原因，也不据假说立即加新网格。已有固定soft监督结果已给出，先由协调依据整个历史决定是否有必要进入新的、有明确性能门的唯一科学方向。

## 继续边界

保留现有强个人/共享系统及全部阴性证据。当前goal ACTIVE、性能NO_GO，非暂停或完成。独立V02续核已真实EXIT0，仍待全文/五图终验后按提交快照完整归档；这不增加训练/NN/OLS。下一方向必须有具体决定，不能把普通蒸馏/集成结果包装成创新/SOTA或重新打开旧评价资料补阳性。
'''
    (R/'NEXT_SCOPE.md').write_text(nxt,encoding='utf-8',newline='\n')
    print(json.dumps({n:dict(bytes=(R/n).stat().st_size,sha256=hashlib.sha256((R/n).read_bytes()).hexdigest()) for n in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md']},ensure_ascii=False))

if __name__=='__main__':main()
