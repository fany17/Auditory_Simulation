"""Format existing D44 scalar evidence into full Chinese report. No scientific computation."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'reports/pub_01/s03/incremental_continuity/long_window_joint_acoustics/run01'
R=RUN/'report_v01'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(n):
    with (R/(n+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def md(data,keys):
    def value(x):
        if isinstance(x,float):return f'{x:.12g}'
        return str(x if x is not None else '—').replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']+['| '+' | '.join(value(x.get(k,'')) for k in keys)+' |' for x in data])
def write(p,s):p.write_text(s.strip()+'\n',encoding='utf-8')

def main():
    s=read(R/'COMPLETED.json');c=read(R/'COST_LEDGER.json');done=read(RUN/'COMPLETED.json');features=read(RUN/'FEATURE_MANIFEST.json')
    fits=rows('FIT_SUMMARY');mean=s['means'];pairs=s['pairs'];groups=s['group_pairs']
    report='''# D44：30 秒共享 EEG 网络与联合 Mel 监督的完整结果

2026-12-04。**六项训练、360 个完整 epoch、1,110,960 次正式优化更新已全部结束且真实退出成功。技术证据可核验；性能目标未达成，科研 goal 仍 ACTIVE。** 既有 64 Hz 预处理 EEG 上，两个从头训练的共享角色只区分 envelope-only（L_E）与 envelope+10-band Mel（L_EM）。三 seed 选中相关性均是 EM 更低，但 TRAIN 正仿射标定后的 MSE 均是 EM 更低；不能将这两个指标说成一致改善。

选中 r 的三 seed 均值为 **E 0.191921216183 / EM 0.190322723338**，差 **−0.001598492845**；标定 MSE 为 **0.247145895072 / 0.245462838943**。两个预先固定的三 seed 波形系统分别为 **E3 r=0.210276517145、MSE=0.244553379020** 与 **EM3 r=0.206270178190、MSE=0.243459914171**。它们都没有超过原同评分支持的个人 C6（r=0.239610235008），不能称 SOTA、方法创新或独立泛化确认。完整表、六张图、真实退出与成本均在本报告及轻量源包中保留。

## 1. 本轮究竟检验了什么

本轮属于 PUB-01-S03_SS07，承接 D43 后唯一科学决定；没有新建患者或外部数据任务。原 426 条 TRAIN / 70 人和 49 条 VAL / 49 人、原 envelope 与 64 Hz EEG、不变的 752 个有效 60 秒评分块 / 2,887,631 个有效评分点。VAL 每人一条记录，五个故事的人数是 6/23/4/7/9；人员已见、开发反复暴露，不能称新盲测。旧 test_seen、test_heldout、ds004408 和任何患者资料在本轮均未读取。

两个角色都使用 30 秒输入、同一 backbone、同 seed 的公共参数逐字节相等、相同窗口顺序和完整 60 轮。L_E 只有 envelope，L_EM 增加十个 Mel 目标及对应三输出头，共多 3,870 个活跃参数。因而这是“增加辅助目标及其头/梯度”的有界比较；没有短窗同架构控制，不能把结果孤立归为长上下文贡献，也不能区分辅助内容、梯度竞争与新增输出头的全部影响。

当前实现是 **SHINE-inspired 自写 adaptation**，不是官方代码复现。我方参数约定与论文不完全相同；作者仓库当时仅 README，不能将自写实现称作者实现。论文的划分、逐记录规范、合并相关指标、AMP 与选点方式等亦不同，不能把不同协议论文数值直接排成 SOTA。这里的输入是既有预处理 EEG，不是新采样的 native raw EEG。

来源：[SHINE v2](https://arxiv.org/html/2602.23960v2)、[作者仓库](https://github.com/xuxiran/SHINE)、[本轮科学决定](../../population_finetuning/run01/COORDINATOR_NEXT_DECISION.md)、[显式结构约定](../../population_finetuning/run01/COORDINATOR_LONG_WINDOW_SPEC.md)、[冻结协议](PROTOCOL_V01.json)、[实际绑定](FORMAL_BINDING.json)。

## 2. 特征、规范与网络：哪些事实已经落实

既有 46 个 48 kHz / FP32 / 单声道原音频文件（TRAIN 41、VAL 5），实际读取 7,944,168,560 字节。每个原文件当前 SHA 核一次，之后复用 stamp。它们是既有资产，没有新下载；首次触发 nominal offset=0，当前共同坐标为 j/64 秒。触发/原 envelope 的既有对齐沿用，**不据此证明硬件物理同步**，不根据相关峰重新移动 EEG、目标或数据划分。

Mel 的唯一固定定义：n_fft=win_length=1200（25 ms）、periodic Hann、hop=375（128 Hz）、居中零填充 600；单边未归一 absFFT²、不对中间 bin 翻倍；Slaney 频率与面积规范的十带 0–5 kHz，no-log。然后显式 41 tap firwin(.5, Kaiser5) 的对称、延迟补偿 1/2 polyphase 降到 64 Hz，边界 constant0。M128=1+L//375，M64=ceil(M128/2)，均覆盖原 N，cohort 没有缩减。FIR 后 **3,470,207 个负值按协议保留**，它们是线性滤波输出，不能悄悄裁成非负后冒称同特征。

新 target 规范仅来自 426 条 TRAIN 的完整 1920 / hop960 窗覆盖并集，每记录每点一次，共 **24,107,520 点、11 通道，零常量通道**；重复故事按实际 record 纳入。此支持不等于每 epoch 的重叠监督呈现，也不等于后续标定的全部原 commonN。VAL 参与统计为 0。原 EEG 仍用既有 D27 TRAIN 规范，没有重滤 EEG/envelope。46 份特征载荷 105,922,880 B / 文件 105,928,768 B；规范、特征及其值只留服务器，详见 [特征清单](FEATURE_MANIFEST.json)。

共同 backbone 627,744 参数：64→96 残差输入适配；八个 96 通道 kernel9、dilation1…128 的门控 depthwise 时域块；adapter 与第2/4/6/8块拼成480→96；两块4头、key/value平均池化8、FFN384 的上下文注意力。local/context 各1×1输出，gate 用 concat192→O，fused=local+gate×(context−local)。所有 Conv/Linear bias、LayerNorm、dropout 等按冻结源显式设置，不为凑论文参数补层。

L_E **628,131** / L_EM **632,001** 个参数均在工程反传中连接；论文所述 631,425 与 EM 相差 576，已明确不是参数完全等价。depthwise multiplier2 用 reshape[B,96,2,T] 同输入通道 value/gate 配对；不是直接切通道两半。CPU 初始化隔离额外 Mel 头 seed+440000，make 前后 CPU/CUDA RNG 不消耗；三对公共初始 SHA 相等。全 30 秒注意力和对称卷积允许未来信息，是离线 30 秒解码，不是在线因果系统，也不是与短窗口 T/W 相同的时间权限。

## 3. 固定训练、部署与尺度规则

TRAIN 每记录 1920 点窗 / hop960，无跨记录拼接；每 epoch **24,686 窗、B8、3,086 更新、真实尾批6**。SeedSequence([seed,44,epoch]) 的无放回 shuffle，两个角色共用排序。各 60 完整轮，0…59 为选点候选，按原 49 人宏 fused envelope r 最早严格最大选择；没有额外 early stopping、−1 起点保护、Mel 选点、按人选模型或事后延长预算。

AdamW lr3e−4 / WD.01 / betas(.9,.999) / eps1e−8，FP32、无 AMP、matmul/cudnn TF32 均关；有限梯度后全局 norm clip5。ReduceLROnPlateau 按每轮同一 VAL r，factor.5 / patience2 / threshold0 absolute / cooldown0 / min1e−7 / eps1e−8。平滑 PCC 为 mean-cov / sqrt((varp+1e−8)(vary+1e−8))；E 的 envelope loss 与 EM 的 envelope+十 Mel 的均值 loss，均 fused+.1local+.1context。常量预测/非恒定目标的 Pearson 梯度保留。两角色 objective 的通道数和求和不同，数值大小不能横比为谁拟合更好。

部署保持 record-local、0 起 1920 不重叠完整窗；非整数尾用真实 [N−1920,N) 输入，只接此前未覆盖的后缀，不 padding、跨人、覆盖已有前缀或做预测 Hann 混合。评分仍用原 Hann 正支持 mask，不把“无预测 Hann 混合”写成取消原监督/评分 mask。每 VAL pass **1,560 输入窗 / 212 record-B8 calls / 2,995,200 输入点**；完整 360 次均保留原752块。r/MSE 先块、再每人均值、再49人等权宏平均，不是全点 pooled correlation；非 finite 直接拒绝，确切零方差相关定义0。

每个 selected 模型另做且只做一次完整 426 TRAIN 部署，12895窗/1777calls；在 **24,297,126 原 commonN 点** 上拟合一个全局物理正仿射 a·pred+b，非正/退化则必须失败而非换方法。六项均合法通过，VAL 不求系数。只标定 selected 的 fused，local/context 与 final 没有另拟尺度；其原始 MSE 只能与同类原始值比较。正仿射不改变 r（实际最大差≤5.56e−17），不能把标定前后 r 当不同候选，也不把下降的 MSE 称为新的波形信息。

## 4. 主比较：相关性与幅值误差不一致（图1）

![图1：主比较与尺度](report_v01/01_PRIMARY_AND_SCALE.png)

图1左为每 seed 的选中 envelope r，中为相同选中模型的 TRAIN 标定 MSE，右为未标定物理 MSE。所有三条线在左面下降、中面也下降：联合任务相关性更差但平均标定误差更低；右面两个 seed 反而更高，说明原始 PCC 模型尺度确实不同。左/中不是同方向的“性能变好”，右面原始数值也不能和中面直接混排。纵轴为放大显示差异，没有显著性星号或独立人群检验。

'''
    report+=md(fits,['role','seed','epoch','selected_r','selected_raw_MSE','selected_calibrated_MSE','final_r','final_raw_MSE'])
    report+='''

E 的 raw selected MSE 三 seed 均值为2.256425944151，标定后0.247145895072；EM 为2.210184297280→0.245462838943。PCC 目标对偏置和正尺度近乎不敏感，因而需要预先允许的 TRAIN 标定桥；这解释了为什么 raw 数值不能作为最终物理 MSE 的唯一比较，却不证明标准化或联合监督产生了额外神经信息。全部原始值、校准结果和末轮均保留，没有只选择对结论有利的指标。

## 5. 完整60轮：早期峰值与后期下降（图2）

![图2：全训练轨迹](report_v01/02_FULL_TRAJECTORIES.png)

图2上排E、下排EM，三列依次为 VAL 人宏r、在线 TRAIN PCC objective 和本轮使用 lr。六个峰值都在第7–10轮；最早严格最大 selected 仍保留，而最后完整60轮（epoch59）全部低于峰值。E末轮r均值0.171127770406、EM末轮0.173149242055；因此“EM在末轮平均r略高”与“EM在预定选点后更低”可以同时成立，不允许根据结果换成末轮主结论。

训练在线目标整体下降、VAL r峰后退化，学习率多次按协议下降至底限。这一观察与优化继续贴合 TRAIN 而验证表现退化相容，但没有静态全TRAIN重评分或泛化因果实验，不能把在线loss等同完整固定权重TRAIN相关性，更不能证明退化唯一由过拟合、Mel梯度竞争或某层引起。各在线值是训练过程中权重不断变化、按窗数加权的 loss；E与EM求和通道不同，图的两行 y 轴也不同。选最大值自身带来优势，本报告没有把 selected>final 当独立机制证据。

完整 [360轮轨迹表](report_v01/EPOCHS.csv) 同时保存三头r/MSE、Mel均r、更新数、梯度norm、lr_used/lr_next、采样排列SHA与累计wall。没有因为末轮不佳事后续训、改辅助权重、扩大epoch候选或开旧test。

## 6. 逐人和故事反例（图3）

![图3：逐人及故事差异](report_v01/03_PEOPLE_AND_STORIES.png)

图3均为 **selected、各自TRAIN标定后 EM−E**，r>0有利、MSE<0有利。左上三seed49人配对，左下MSE，黑线为每人三seed标量差的均值，不是三模型波形集成；右侧按同一人员所属story汇总。

'''+md(pairs,['seed','people','delta_r','delta_MSE','positive_r','negative_r','higher_MSE','lower_MSE'])+'''

三seed整体r差都负，但各仍有20/19/22人改善。按人先取seed均值后，20人r正、29人负；MSE26人下降、23人升高。因此均MSE好不表示每个人好，也不能从阳性人员重组候选。三seed复用同一批49人，不是147个独立受试者；没有对这组探索反复开发VAL另作独立显著性或外推。

'''+md(groups,['seed','story','people','delta_r','delta_MSE'])+'''

在seed均值上，四个story r差为负，仅podcast30为正；book5_2三seed均负。podcast30也贡献更大的MSE下降，podcast15/21的平均MSE却升高。VAL每人只属于一个story，五组没有跨story重复人员，是**人与内容混杂**；不能把不同组的差当纯内容因果效应、把五组当五个独立实验，或据此只部署某个story版本。

## 7. local/context 与十个 Mel 频带（图4）

![图4：分支与辅助任务](report_v01/04_BRANCH_AND_MEL.png)

图4左中是两角色同一个 selected 权重的三分支原始r，右为EM三seed各band宏r的均值，三个head颜色在右图一致。local分支本身八层k9/dilation1…128的理论感受野为2041点（约31.9秒），已接近/超过30秒输入长度，并非独立训练的短窗控制；边界处仍有padding效应。context/fused明显高于local；E的fused均值0.191921216183、context0.191767909451、local0.155129188588，EM分别0.190322723338/0.190129954101/0.157105603900。fused很接近context，不能据此宣布gate有独立贡献：三头共同训练，没有另训“无context/无gate”的匹配控制，权重和训练依赖不能删除后当架构消融。

右图首Mel带相关约0.108，之后较低；第5带附近约0.044，最末带约0.040，local总体更低，fused与context几乎重合。它表明模型输出包含有限的辅助目标相关，**并不说明这些声学维度改善了主envelope**，主比较反而是r下降。各Mel band是功率单位，带间尺度与能量不同；其原始MSE不能跨band简单当共同难度或与envelope MSE比较，未对Mel另作标定。目标无log及线性FIR负值属于冻结适配，不冒称严格等价论文的未公开实现。

六状态三头全部原始envelope指标见附录；Mel每seed/状态/头/带的180行、8820人带行、135360块带行均保留，没有以Mel优点选epoch或改主终点。末轮Mel指标也在表中，但没有末轮新NN或重新计算任何缓存。

## 8. 两个固定三seed系统与强参考（图5）

![图5：固定集成与强参考](report_v01/05_ENSEMBLES_AND_REFERENCES_V02.png)

图5右侧从“单seed分数均值”连到“一个三seed物理波形均值系统”，不是样本量增加的统计重复。两个系统均严格在各selected的正仿射物理预测上按1/3混合，0新NN/优化/系数搜索；三seed成员全纳入，不按VAL挑成员。两者r提升到0.210276517145 /0.206270178190，但EM3仍较E3 r低、MSE更低。三专家推理成本不能写成单模型成本，也不能将三seed系统当三次验证。

左图为原已发布同752块支持的参考值，旧结果没有重放或改写。个人C6是一个六专家系统；D30 C和D33 K显示三seed标量均值，不能误称六专家波形平均。L_E3与C6 r差−0.029333717863，L_EM3差−0.033340056818。共享/个人训练、3/6专家、原短窗与本轮30秒全未来权限、规范与训练成本均不同，比较用于更强性能门，**不是等计算架构消融**。本轮单seed高于较弱共享W并不代表已经超过强个人专家/现有候选，也没有满足创新或SOTA目标。

'''+md(rows('REFERENCE'),['system','r','expert_members','scope'])+'''

参考原文：[D29](../../personal_transformer_control/run01/REPORT.md)、[D30](../../fixed_fusion_diagnostic/run01/REPORT.md)、[D33](../../source_held_reliability/run01/REPORT.md)、[D39](../../fixed_multiseed_waveform/run01/REPORT.md)、[D43](../../population_finetuning/run01/REPORT.md)。这些数值继承历史开发暴露；本轮没有开启新盲test或外部。

## 9. 完整成本与继承边界（图6）

![图6：成本](report_v01/06_COSTS_V02.png)

图6左是六fit本身科学wall，EM约59–60分钟、E约57分钟；中间worker和、CPU和、队列时间是不同区间，不能混加或称GPU活跃时间；右把累计checkpoint写入和报告前根目录实际存量分开，不把反复原子写盘当最终占用。

'''+md(fits,['role','seed','wall_seconds','CPU_seconds','maximum_RSS','maximum_CUDA_reserved','checkpoint_bytes','checkpoint_seconds'])+f'''

正式更新 **{c['updates']:,}** / 360完整轮，另4个TRAIN工程更新明确丢弃，工程状态没有用于正式起点。监督窗 **{c['train_windows']:,}**；EEG输入和envelope监督各 **{c['train_EEG_and_env_points_each']:,}** 点呈现；joint的Mel标量目标 **{c['Mel_scalar_targets']:,}**。这些是重叠窗/多轮呈现，不是不同数据点数。

六fit科学wall和 **{c['worker_seconds']:.6f} s（{c['worker_seconds']/3600:.6f} h）**，CPU和 {c['CPU_seconds']:.6f} s（{c['CPU_seconds']/3600:.6f} h），真实worker Popen.wait和 {c['true_wait_worker_seconds']:.6f} s；整队列 {c['queue_seconds']:.6f} s（{c['queue_seconds']/3600:.6f} h）。TRAIN标定65.648415秒已包含在fit wall，不再重复相加。两卡每卡一fit，4CPU/worker；峰RSS {c['maximum_RSS']:,} B，峰CUDAreserved {c['maximum_CUDA_reserved']:,} B，reserved不是模型参数尺寸或全GPU活跃量。

全部VAL **{c['VAL']['windows']:,} 窗 / {c['VAL']['calls']:,} 调用 / {c['VAL']['input_points']:,} 输入点**；六次TRAIN标定 **{c['TRAIN_calibration']['windows']:,} 窗 / {c['TRAIN_calibration']['calls']:,} 调用 / {c['TRAIN_calibration']['input_points']:,} 输入点**，实际全TRAIN目标累计{c['TRAIN_calibration_points']:,}点。调用均record-local/B8，尾窗真实输入重复区域也算入成本；不能用评分点数代替模型输入量。

原始record数组访问事件23,340（每fit3,890），去重每fit475；这是preload与各轮原目标/标定的访问计数，不等于23,340个独立文件或全部重复读盘字节。完整GPU cache载荷 E7,080,364,460 B / EM8,169,651,300 B，没有物化全部重叠窗。累计checkpoint写入 **{c['cumulative_checkpoint_bytes']:,} B**、保存时间 **{c['checkpoint_seconds']:.6f} s**；后处理开始前root实物 **{c['root_bytes_before_report']:,} B**，后续轻量图表/镜像另计。两last/两best原子bank、selected/final、恢复证据CURRENT、完整TRAIN预测都在服务器，0本地数组/权重回传。

固定音频特征科学86.944975秒 / CPU228.185486秒，父wait87.898273秒；工程科学22.733652秒 / CPU22.496623秒，父wait24.477746秒。独立纯合成和四次工程预算不作正式性能样本，0VAL pilot。后处理科学图表只读JSON/CSV，真实Popen.wait3.806214秒，0NN/优化/校准/科学数组解码；它不是独立审计。

本轮**无预训练神经权重继承**，但复用了原EEG/envelope预处理、D27 TRAIN EEG规范与既有原音频，历史成本未计入这次新worker和；不能将那些资产的成本说成零，亦不能把强T/W全部历史训练当作本轮已执行。新音频特征/target norm成本已显式列出。固定三seed系统的每record推理需要3个选中网络，规范和标定是既有TRAIN拟合，0VAL部署统计。完整账本见 [COST_LEDGER](report_v01/COST_LEDGER.json)，原各fit/退出可追溯，不将8GiB根/24h-fit/96h-queue保护上限当实际耗时或性能。

## 10. 验证范围、原件和失败边界

原六fit各自身PID/UID/startticks对应true Popen.wait EXIT0，root COMPLETED/EXIT0、SUPERVISOR_EXIT passed、FINALIZE_EXIT0均齐；没有恢复、自动重试、训练失败后悄悄重跑。规范/模型纯合成、4个真实工程更新与最终正式源绑定独立保留。源预审发现的通道gate配对、CPU初始化CUDA随机流、toy坐标FP32精度问题均在第一次执行前修正，不冒称发生了未发生的科学失败。

独立审计由协调结果前预冻结后真实执行，worker3667464 / UID1012 / ticks159506022、真实Popen.wait EXIT0，科学13.702306秒 / CPU17.837360秒 / 父wait14.204609秒。140,255检查范围：46feature身份；预定两个原音频各三帧独立STFT/Slaney/FIR（差0），**不是重新提取全部音频**；全TRAIN24107520点规范；六CURRENT/Adam/终态/360点最早严格选点与调度；全部selected/final fused9024块及selected额外两头9024块；六完整已存TRAIN预测的独立双遍OLS；两固定三seed波形评分。评分最大差1.7763568394002505e−15。

另有预定12次B8/96窗的selected和final首记录首1920点三分支有限NN点检，最大差1.4210854715202004e−14。它复用已审核的生产模型，**不是独立网络公式推导、全EEG前向重放或所有中间epoch缓存重新评价**。大累计moment最大绝对差1.4901161193847656e−7，在既定abs1e−9+rtol1e−10门内；不把全部误差统一说成1e−15，也未据结果放宽门。审计0optimizer、0VAL标定。见 [数值独立审阅](COORDINATOR_NUMERIC_REVIEW.md)、[服务端原回执](coordinator_audit_v01/server_mirror_v01/COMPLETED.json)、[真实退出](coordinator_audit_v01/server_mirror_v01/EXIT.json)。

首次协调轻量镜像因本地/服务器FROZEN JSON序列化字节差异严格停止，原本地保留；语义相同核实后服务端原字节另存server_mirror_v01且SHA核验，没有重算科研/改冻源。执行者的475项白名单镜像SHA/CRC/原字节均核，通过 [LIGHT_MIRROR_RECEIPT](LIGHT_MIRROR_RECEIPT_V01.json) 追踪；AFFINE、norm、所有PT/NPY/NPZ/音频/信号不进入本地或Git，参数仅保路径/大小/SHA。

技术核验为 **PASS_WITH_LIMITATIONS**，主相关性能为 **NO_GO**。独立数值PASS不能代替独立泛化、科学阳性或最终图文终验；全文六图供协调一次实际审阅后再绑定归档。后续方法只由完整证据另定，本轮不自动追加Mel权重、频带/窗口/架构网格，不开旧test/外部，不以阴性为由修改原cohort。当前goal保持ACTIVE。

## 11. 全量标量表与附录

以下15张CSV全部保留。大逐块表不在HTML逐条展开，以可检索源表交付；没有省掉不利seed、head、末轮或故事。epoch表为完整360行，不仅峰值附近采样；Mel无波形回传。

'''
    links=[dict(table=n,rows=count,path=f'[完整CSV](report_v01/{n}.csv)') for n,count in s['rows'].items()]
    report+=md(links,['table','rows','path'])+'\n\n### A. 全44条主宏指标（状态与尺度分开）\n\n'+md(rows('MACRO'),['role','seed','state','head','epoch','r','MSE'])
    report+='\n\n### B. 全16条均值/单系统结果\n\n'+md(mean,['role','state','head','seed_rows','r','MSE'])
    report+='\n\n### C. 全49人EM−E配对seed均值（不是波形集成）\n\n'+md(rows('PAIR_PEOPLE_MEAN'),['subject','story','E_r','EM_r','delta_r','E_MSE','EM_MSE','delta_MSE'])
    report+='\n\n### D. 全180条辅助band宏结果\n\n'+md(rows('MEL_BANDS'),['seed','state','head','band','r','MSE'])
    report+='\n\n### E. 全360个epoch主要轨迹（原CSV另含各头/梯度/采样/成本）\n\n'+md(rows('EPOCHS'),['role','seed','epoch','updates','train_objective','VAL_r','VAL_MSE','lr_used','lr_next','selected_epoch'])
    report+='\n\n结论边界：该完整30秒自写适配中，联合Mel并未提高预定主相关指标；固定集成仍未超过强C6。MSE改善、辅助band相关和context较强均是需保留的事实，不能替代主性能门或被升级成已证明的机制。所有原结果封存，下一科学决定另行记录。\n'
    write(RUN/'REPORT.md',report)
    write(RUN/'REVIEW.md','''# D44 执行者完整复核

2026-12-04。执行者已逐张实际查看六张canonical PNG，逐表核对360轮、44宏状态与全部配对/成本；没有新数组读取、NN、优化或重新标定。技术与证据可交付 **PASS_WITH_LIMITATIONS**，主相关性能 **NO_GO**，科研goal ACTIVE，不代表SOTA完成。

## Technical validation

六fresh fit各60轮/185160更新，总1110960，真实自身身份与Popen.EXIT0一致；root及finalize真退出齐。426TRAIN/49VAL/752块/2887631支持不变，475record allowlist；3seed公共backbone初始化SHA配对。全部6fit×2状态×3头=36个selected/final分支指标，再加六selected标定和两固定ensemble，共44宏/33088块/2156人行/220story行，Mel180band/8820人带/135360块带、360轮、147人配对/49均人、20组配对完整。元数据与统计文件按明确白名单镜像，PT/NPY/NPZ/norm/a,b全部serveronly。

协调预冻独立审计已真实PASS/EXIT0：140255检查，评分max1.77636e−15，有限12 B8 NN max1.42109e−14，累计moment绝对1.49e−7按原abs+rel门通过；不是全EEG或全部中间权重重放。规范全TRAIN、六已存TRAIN预测OLS及全选点/调度/保存状态均实际覆盖，0VAL系数拟合。首次FROZEN镜像字节差异中止和server_mirror原件保留，不冒称科研失败/复算。

## Acceptance validation

EM−E三seed r均负而标定MSE均负；逐人seed均值r29负20正、MSE23升26降。五story四个均r负，podcast30正且有较大MSE降低；story与person混杂，未据此选择部署。selected峰在7–10轮、末轮均r降，完整onlineTRAIN下降和lr变化只支持有限轨迹描述，未宣称唯一退化机制或充分全局收敛。E3/EM3是单一三专家波形系统，不是三次独立验证，均未过C6更强性能门。raw/标定/final/分支的尺度不可静默混用。

图1双指标相反和raw尺度；图2完整60轮而非峰附近选段；图3全49人及五story反例；图4local/context/Mel头为诊断非独立架构消融；图5同支持但非同训练/时间权限/专家数量比较；图6科学wall、CPU、队列与IO存量边界。六图均实际查看可读，原V01图5/6保留；仅图5标题改为项目旧报告参照、图6图例移到柱图外的布局V02，数值表不变，没有因结果增矩阵。

## Parent consistency

原SS07/PUB-01范围与公开数据边界不变；旧test/外部/患者关闭。现有64Hz预处理EEG、全30秒未来上下文，明确SHINE-inspired自写adaptation而非官方复现或新方法。完整负结果不触发自动新fit/更改Mel权重/窗口/纳入人群。下一科学方向需协调根据完整证据另定。完成当前交付并不完成科研goal。

执行者复核不冒充协调最终全文/图文审阅；独立审计和原真退出已可追溯。完整档案须纳入随后真实COORDINATOR_FINAL_REVIEW，不能提前写已完成归档或浏览器渲染检查。
''')
    write(RUN/'NEXT_SCOPE.md','''# D44 后续边界

当前D44六fit及预定数值审计已真实完成，完整六图/中文REPORT/REVIEW已落；正进行全文实际终验与绑定归档。本轮主相关性能未超过既有强C6，goal ACTIVE。当前没有获准的新科学训练矩阵，不因本轮阴性自动扩大辅助权重/频带/窗口/epoch或开旧test/外部。

证据约束：EM三个seed选中r均比E差，TRAIN正仿射MSE均更低；早期峰值后退化、分支context较强、少数故事/人员改善不构成联合监督有效的证明。完整60轮已按原协议结束，不使用末轮相对E的小优势替换选点规则。不把E3/EM3普通集成当创新或三次独立验证。

下一步由协调在实际读完整轨迹、分支、配对与成本后冻结唯一方向；执行者只完成现有结果精确提交、zongjie全文/六图/全部轻量表与原退出的可追溯封存。没有新NN、optimizer、标定、数据下载或性能查询授权。原426TRAIN/49VAL、公开数据边界和所有既有失败/源不改。
''')
    plan=(RUN/'PLAN.md').read_text(encoding='utf-8').split('## 当前终态：D44完整结束，目标仍ACTIVE')[0]
    plan=plan.replace('当前正式尚未启动，待实际一次bound review后直接launch','历史准备时正式尚未启动，后已按bound review实际launch')
    plan=plan.replace('## 当前实际运行：D44 ACTIVE','## 历史实际运行：D44 ACTIVE')
    plan=plan.replace('两卡各一fit按固定六fit/60完整轮自动队列继续，训练未完成、没有最终性能结论。','此为启动阶段历史快照：当时两卡按固定队列继续、训练未完成；实际终态见下节。')
    plan+='''

## 当前终态：D44完整结束，目标仍ACTIVE

2026-12-04。原唯一队列六fit全部60完整轮/每fit185160更新，1110960正式更新，6真Popen.EXIT0、FINALIZE_EXIT0、rootCOMPLETED/EXIT0及SUPERVISOR_EXIT passed齐全。预冻独立审计真实PASS，限定140255检查、规范/六OLS/全选中与末轮评分及12 B8 NN有限点检，详见COORDINATOR_NUMERIC_REVIEW。E/EM三seed平均r.191921216/.190322723；固定E3/EM3 r.210276517/.206270178，均低强C6。完整REPORT/REVIEW/六图/15张表已落，进入全文实际终验/精确提交/归档；无新增训练或额外性能矩阵，旧test/外部关闭，不冒称目标完成。
'''
    write(RUN/'PLAN.md',plan)
    print(json.dumps({n:hashlib.sha256((RUN/n).read_bytes()).hexdigest() for n in ['REPORT.md','REVIEW.md','NEXT_SCOPE.md','PLAN.md']}))
if __name__=='__main__':main()
