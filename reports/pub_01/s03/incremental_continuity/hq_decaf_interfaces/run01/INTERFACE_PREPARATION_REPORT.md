# HappyQuokka 与完整 DECAF：真实接口、两种执行方式与候选预算

2026-12-02 · PUB-01-S03_SS07 · **源码/JSON 元数据准备完成，尚未冻结或启动新模型**。

本页保留最初准备阶段的候选和0NN口径；随后协调已确定D34矩阵，完成12次真实TRAIN工程更新及定向合成修正。当前正式源码/预算/阶段状态以[FORMAL_PLAN.md](FORMAL_PLAN.md)为准；下面的“HQ只选末轮”等初始建议已被协调的100检查点选优取代，不作为当前执行协议。

建议保留三个科学角色，在同一批选定权重上同时给出原生窗口诊断和原 752 块开发比较，不另训练第二套矩阵。官方 HappyQuokka（HQ）与完整 DECAF 的 EEG 分支在条件器、输出、dropout 和训练采样上均不同，不能合并；DECAF 仓库独立 `happyquoka` 配置也不是完整模型的匹配控制。当前建议采用论文 HQ 的 5 秒、1000 轮，以及固定 DECAF 代码的 224 点当前/224 点过去 EEG、192 点包络上下文和 lag0。这是本数据/本划分下的 **adaptation**，并未复现两篇论文的原始 benchmark。

本轮只在2203读取公开源文本和既有 JSON，作者模块导入、信号数组读取、NN、optimizer 和新 fit 全为0。两份实际元数据执行成功回执为 [metadata_v01/COMPLETED.json](metadata_v01/COMPLETED.json) 和 [deployment_geometry_v01/COMPLETED.json](deployment_geometry_v01/COMPLETED.json)。D33 已报告、归档和独立核验，本准备不重跑 D33、不改 C/K/T/W/TT/WW，不读取旧 test 或外部数据。

## 来源固定与许可

| 对象 | 实际固定来源 | 本轮实物与边界 |
| --- | --- | --- |
| 官方 HQ | `jkyunnng/HappyQuokka_system_for_EEG_Challenge`，commit `cad9ddc55953a6e5d33609fa63136e65e9f9b853`，tree `a20219fa73f06bacd2de405eac719a32c69d295d` | 9个必要文本，21,826 B，位于2203 `s03_hq_decaf_interfaces_20261202/server_only_sources/<commit>/`；GitHub blob 字节核对。仓库 metadata license=null，树无LICENSE/NOTICE/COPYING。**没有将作者源码回传或vendor到本地/Git**。后续本地只写自己的模型实现/接口，并标明来源与未证等价性。 |
| 完整 DECAF | `carankt/DECAF`，commit `f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332` | 复用既有固定文本；17份必要依赖核对原Git blob，补取同commit的调度器1份，共18份207,768 B。MIT许可。未执行原main。 |

HQ raw端点超时后使用公开Git blob API取得同一提交文本，不涉及数据/权重。原超时回执保留。DECAF首次依赖整理发现旧索引未包括调度器，原失败回执保留，随后补齐固定版本；不是作者模型失败，也没有科学试跑。来源索引与实际回执见 [HQ_SOURCE_INDEX.csv](HQ_SOURCE_INDEX.csv)、[SOURCE_ACQUISITION_COMPLETED.json](SOURCE_ACQUISITION_COMPLETED.json)、[DECAF_NECESSARY_SOURCE_INDEX.csv](DECAF_NECESSARY_SOURCE_INDEX.csv)、[DECAF_SOURCE_REUSE_COMPLETED.json](DECAF_SOURCE_REUSE_COMPLETED.json)。

[HQ 原文](https://arxiv.org/html/2305.06806v1) 的实现细节为5秒裁窗、8层/2头、1000轮；[固定官方训练入口](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/blob/cad9ddc55953a6e5d33609fa63136e65e9f9b853/train.py) 默认10秒。二者不同，必须事先择一，不能从VAL成绩选择。DECAF论文3秒、500 ms延时、最终融合输出回授的描述，与本固定代码3.5秒当前段、同索引EEG和重新解码过去EEG的路径也不同，已有[完整协议审计](../../metadata_review/code_review/decaf_protocol_20261106/REPORT.md)；此处保留这些差异。[DECAF 原文](https://arxiv.org/html/2602.19395v1)

## 三个角色与完整活跃链

| 项目 | 官方 HQ 参照 | DECAF 匹配 EEG-only | 完整 DECAF |
| --- | --- | --- | --- |
| EEG网络 | 64→128核7预卷积，8层Pre-LN FFT、2头，FF1024、核9/1，无位置编码 | 采用完整DECAF实际当前分支相同结构 | 与匹配控制相同EEG结构 |
| subject | 真实ID−1作one-hot71，Linear71→128加在预卷积后；参与TRAIN与VAL | `g_con=False`，分配的9216个条件器参数不影响输出 | 同左 |
| 输出 | 线性，无sigmoid | 线性后sigmoid，再按当前224点做 `(p−min)/(max−min+1e−6)` | 当前同左；过去分支用于forecast的预测是**未经当前minmax的原sigmoid输出** |
| dropout | 外层0.3，attention内部0.1 | 外层0.6，attention内部0.1 | 同左；forecaster内部0.1 |
| 包络先验/门 | 无 | 无；控制只能移除历史支路，不能换成独立256维配置 | past224目标/预测取末192→Conv1→128核7+LN→2层128 GRU→末hidden→128→224→sigmoid；动态2→16核5→8核3→1核1门，先验与当前凸融合 |
| TRAIN路径 | EEG和subject预测当前目标 | 当前EEG预测当前目标 | 原作者teacher：过去真实包络独立minmax后取末192，ratio代码全为1.0；当前EEG分支同时训练。无预训练权重、无冻结分支 |
| 实际部署 | EEG+已见subject | 当前EEG | 过去224 EEG经同一EEG网络得到原sigmoid预测，末192送forecaster，与当前输出融合；每窗GRU重置，无持久上一融合输出反馈 |
| 声明参数 | 11,094,273 | 11,094,273 | 11,405,986 |
| 输出活跃参数 | 11,094,273 | 11,085,057 | 11,330,466 |

参数由固定构造式逐项推算，未实例化网络。[PARAMETER_FORMULAS.csv](metadata_v01/PARAMETER_FORMULAS.csv)。完整模型forecaster声明311,136，活跃244,832：`output_norm`256与attention66,048虽然执行，结果未被最终`h_n[-1]`输出使用，因此66,304无输出梯度；加上关闭的subject9216，共75,520非活跃参数。动态门577全部活跃。未来实现保留完整作者链，不能悄悄删除这些分配/计算再称逐运算等价；未证明活跃参数数目等于实际梯度非零元素数。

构造顺序也不同：官方HQ先建fc，DECAF先建conv且完整模型先建forecaster。相同seed不保证两个控制EEG初始值相等。建议未来工程先构造完整DECAF，再把其初始EEG状态复制给匹配控制；共同shuffle/current输入和dropout规则一致，保证初始化控制。训练后权重当然独立。静态源码见[官方模型](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/blob/cad9ddc55953a6e5d33609fa63136e65e9f9b853/models/FFT_block.py)、[官方子层](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/blob/cad9ddc55953a6e5d33609fa63136e65e9f9b853/models/SubLayers.py)、[DECAF HappyQuoka](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/src/models/happyquoka.py)、[完整模型](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/src/models/two_branch_model_recursive.py)、[forecaster](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/src/models/envelope_forecaster.py)。

## 输入、归一化和目标尺度

实际映射是一条原manifest记录对应一组，426 TRAIN/70人/24,297,126点，49 VAL/49人/2,935,045点；记录键和subject×story均唯一，最大ID71，全部VAL人在TRAIN。one-hot保留71维缺号映射，不压成70/49。所有TRAIN记录≥640点，故两个HQ长度都能裁取。点数取既有`common_samples`，不读数组重新延长边界。[RECORD_GEOMETRY.csv](metadata_v01/RECORD_GEOMETRY.csv)

官方HQ loader不再归一化，假设挑战输入已经标准化；本数据与该挑战发布物并非相同。建议HQ适配用原426 TRAIN拟合每EEG通道mean/std及一个目标mean/std，整个TRAIN/VAL固定应用；目标预测先按这组TRAIN统计逆变换。若现有标准化资产可以证明等价才复用，不凭文件名宣称已经满足。这些统计尚未拟合。本轮没有读取包络或EEG值。

DECAF代码对当前EEG224和过去EEG224**各自**按时间求每通道均值/总体std（NumPy ddof0），分母`std+1e−8`，不跨记录/当前过去合并。该处理允许使用整个当前块，包含块内未来。TRAIN当前/过去真实包络各自独立minmax、原代码无常量epsilon，之后才取过去尾192；默认滤波none。建议保留非退化窗的精确规则，常量目标窗明确置0并计数，PCC退化计0且不借此删窗；这是必要数值适配，未来需合成验证。VAL模型输入不得接触真实包络，也不从VAL真值推算minmax或恢复尺度。[loader](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/src/data/eeg_dataloader.py)

局部minmax后的DECAF预测不能直接当物理包络，也不能用每个VAL窗的真min/max去逆变换。为统一物理MSE，建议每个**已选定**模型只加一个全局正斜率仿射映射，使用完整合法TRAIN预测与原目标的充分统计闭式求解：`a=max(Cov(p,y)/Var(p),1e−6)`，`b=mean(y)−a·mean(p)`；`Var≤1e−12`时a=1、b按均值差，计退化。原Hann有效目标mask、record内完整native瓦片、按点等权，TRAIN从头一次eval/dropout-off预测后流式累计，不缓存特征。HQ在逆TRAIN目标标准化后也采用相同映射，避免只有DECAF多一个尺度自由度。一个模型只有一对a/b，不按人、story、VAL或seed成绩挑选。9模型至多9次闭式尺度校准、18标量；**它不是神经网络fit，但仍是新增校准，须写入正式矩阵/成本**。

全局正仿射不改变非退化PCC；物理MSE同时报告校准前/后，并给a/b与TRAIN误差。原生窗口PCC可直接对原始目标计算；不重现依赖VAL局部minmax的L1/归一化MSE，后者不作为合法部署指标。训练数据上的校准残差偏乐观，不称OOF。每次改checkpoint都不能复用别的checkpoint尺度统计。本项是当前**建议**，尚未获正式矩阵冻结，不会现在拟合。

## 两个可执行选项；只选择一套训练

### A：固定代码语义的原生窗口参考

HQ采用固定代码10秒640点；1000轮，每条记录每轮只随机裁一次，B64/drop_last，末轮固定权重。HQ VAL按640连续无重叠切窗、尾部丢弃。DECAF保留224当前+224过去、末192包络context、TRAIN448整体hop89，原生VAL448整体hop448，只对后224输出；实际预测历史路径取代原`forward_teacher_forcing`。原生窗口PCC作为参考：HQ的逐窗平均同时列人员宏平均，DECAF按人员平均窗口PCC。即使此选项也不能称论文精确复现：数据/划分、HQ的论文5秒、DECAF的teacher VAL和500ms来源都不同。

该选项的DECAF原生6518个VAL窗口**缺失原752块内1,447,119个有效目标点，所有752块都有缺口**。因此不能拿原生平均r与C/K的60秒r直接排名。它适合确认代码语义；若主目的仍为当前强baseline比较，仍需从同一权重补B所述密集预测，不另训练。此选项不是“原样运行作者main”：两个main都会自动读test，且HQ原main没有明确best模型，必须由受限自有入口执行。

### B：论文HQ采样 + 完整代码DECAF，统一原752块（首选）

HQ采用原论文5秒320点，其余完整官方结构、1000轮采样和优化器保留。固定最后第1000轮为HQ主权重：原main没有best/early-stop，因而不新增100次VAL搜索；省略中途VAL只影响观察/计算，不改变训练更新。每10轮保存的作者输出改为CURRENT+FINAL及完整标量轨迹，明确是存储/观察适配。DECAF两角色采用上限10轮/patience3，每轮用真实预测历史路径的原752块、49人等权平均r选点，严格`>`更新，无teacher VAL。记录所有实际轮和最后轮，但主结果只按该预设选点，不逐人挑epoch。改用部署VAL而非teacher/native窗口来选点是显式方法适配。

VAL先一次取得完整320/224点瓦片，输入不padding、无重叠，丢弃未满瓦片尾。实际JSON已经证明：**这些完整瓦片覆盖原752块全部2,887,631个有效点**，HQ无需新尾窗；DECAF无需为评分补record尾。DECAF瓦片k的过去224恰是瓦片k−1：缓存其原sigmoid EEG输出，取末192送GRU即可，不重复EEG网络，不反馈上一最终融合结果。每个记录第0瓦片没有过去，仅使用当前匹配EEG输出；原mask排除t0，实际warmup评分点是49×223=10,927，占2,887,631点约0.3784%。这部分计数、包含warmup主表及去warmup的共同支持敏感性均需报告；不得静默删去主评分点。后者只是同权重/同预测的评分诊断，无额外fit。

原生DECAF窗口就是224网格中的奇数瓦片，既有原生6518窗口全部可由同次预测抽取；HQ原生5秒窗口即同一输出。因此**一次预测足够原生和统一两种评分**，不要据评分差再训练A。原生窗口平均与完整60秒PCC是不同量，拼接中每窗minmax造成的水平/尺度跳变也可能损害60秒PCC，必须如实显示。全部3seed/49人/每story/原752块均保留，不按人或story删选。计划接口与计数见[deployment_geometry_v01](deployment_geometry_v01/COMPLETED.json)。

建议lag0的依据是固定代码实际同索引及本项目已定义的EEG/目标坐标。论文500ms若显式实现为目标`t`读取EEG`t+32`，会增加当前和过去EEG权限；JSON证明它在原752块没有越界，但不能据此证明已恢复论文数据的延迟。32点条件预算仅作比较，不并行再训一套，也不凭VAL决定选0还是32。未来全系统时间声明：HQ5秒块允许块内最多319点未来；DECAF当前224点允许223点未来，过去分支虽只读当前块之前的EEG，门的居中卷积和当前minmax仍使用当前整个块。不是样本级在线因果，3秒包络context也不等于3秒当前EEG。

完整DECAF选定checkpoint后保留三个部署结果：原始预测历史；直接取该模型已缓存的当前EEG分支（强制prior权重0）；将同一可用过去192点预测按时间反转，再过冻结forecaster和动态门。三者当前EEG/encoder输出、权重、输出尺度完全固定，首224无历史处统一EEG fallback；反转不读真包络/未来/其他人。零prior控制不是另训的EEG-only控制：它保留完整模型联合训练得到的encoder，区分联合训练与实际先验使用。只用原始部署选epoch，干预不选点、不拟合新尺度、不调history长度。反转额外3seed×13,027=39,081个forecaster/gate窗口，717个按record B64调用；**0额外专家EEG前向/fit**。这是同一首选矩阵的最小顺序诊断，不是第四架构。[INTERVENTION_BUDGET_V01.json](INTERVENTION_BUDGET_V01.json)

## 优化与真实访问预算

HQ：Adam初始0.0005，betas(.9,.98)、eps1e−9、WD0；StepLR每50轮×.9，epoch后step。损失逐窗`−r+0.2L1`，官方Pearson分母开方后加1e−6。每轮426组shuffle/drop_last后用384个crop、丢42组（每轮重新shuffle，不永久排除），1000轮每seed6000更新/384000crop。不是将426条信号完整遍历1000次。[固定loader](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/blob/cad9ddc55953a6e5d33609fa63136e65e9f9b853/util/dataset.py) · [固定loss](https://github.com/jkyunnng/HappyQuokka_system_for_EEG_Challenge/blob/cad9ddc55953a6e5d33609fa63136e65e9f9b853/util/cal_pearson.py)

DECAF两角色：B64/drop_last，TRAIN每记录448整体hop89，当前和过去各224点。Adam首步3e−4，默认betas(.9,.999)/eps1e−8、WD0；每步optimizer先更新，再按Noam设下一步LR。`128^(−.5) min(s^(−.5),s·warmup^(−1.5))`，warmup=3×4235=12705步，峰约7.84165408e−4，不额外乘3e−4或注释的0.1。损失`(1−r)+0.2L1`，两方中心平方和各加1e−8再开方。它也不是论文公式`L1−.2r`。完整teacher路径只需当前EEG一次，过去真实包络不是第二次EEG训练前向；匹配控制有同样当前样本与优化目标。[调度器](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/src/train/optimizer_schedule.py) · [实际loss](https://github.com/carankt/DECAF/blob/f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332/src/train/losses.py)

| 候选/每seed | 轮/上限 | 每轮窗口/步数 | 更新上限 | 当前目标呈现 |
| --- | ---: | ---: | ---: | ---: |
| HQ论文5秒 | 1000固定 | 426抽样组→384crop / 6 | 6,000 | 122,880,000 |
| HQ代码10秒（A替代，非额外臂） | 1000固定 | 同上 | 6,000 | 245,760,000 |
| DECAF每角色lag0 | ≤10/pat3 | 271,064→271,040 / 4,235 | 42,350 | 607,129,600 |
| DECAF每角色+32（未选替代） | ≤10/pat3 | 270,946→270,912 / 4,233 | 42,330 | 606,842,880 |

首选3角色×3seed（1024/2026/31415）共9神经fit，上限 **272,100更新、4,011,417,600当前目标点呈现**。目标呈现包括重叠/重复，不能当独立样本或与D33不同阶段更新等算力。DECAF实际早停少于上限时逐轮账本记录，不能预称已完成预算。[完整条件预算CSV](metadata_v01/TRAIN_BUDGETS.csv)

选点/最终尺度的额外推理也计预算：每个HQ selected TRAIN pass为75,733个320瓦片/1,343个按record B64批，VAL为9,142/163；每个DECAF角色为TRAIN108,233个224瓦片/1,937批，VAL13,076/239。完整DECAF在TRAIN107,807、VAL13,027个瓦片额外运行forecaster，前一EEG输出复用；每记录1个warmup。三seed、DECAF每角色最多10次部署VAL，HQ仅末轮一次VAL，另全部9个选中模型各一次TRAIN尺度pass：EEG网络窗口合计最多1,688,583（其中TRAIN876,597、VAL811,986），按record B64调用最多30,480；原始forecaster窗口最多714,231（TRAIN323,421、VAL390,810），加反转干预后753,312。原生/60秒共用这些预测，无第二次专家NN。selected缓存只需HQ及匹配EEG各一个输出、完整模型的原sigmoid当前与融合输出，三seed共281,764,320 B上界，另原目标和索引，预留512MiB；每次best更新绑定对应checkpoint，不保留所有epoch的密集预测。工程时还须把实际forward的padding/batch尾计入，不能拿窗口数学数直接冒称GPU实际核调用已验证。

## 资源准入与仍待工程测量的量

2026-12-02 07:23 UTC只读资源实测：SATA空闲110,401,097,728 B，扣64GiB保留后41,681,620,992 B；两L40各46068MiB、仅14MiB/0%、无compute client。MemAvailable约1.45TiB。[RESOURCE_BUDGET.json](metadata_v01/RESOURCE_BUDGET.json)。这是瞬时快照，正式启动仍需核空闲，不占用他人GPU。

候选单卡一个worker、双卡最多2并发，每worker科学import前绑定4CPU、RAM≤16GiB；GPU建议准入上限32GiB/worker（metadata_v01最初候选16GiB保留，不把未经测量的16GiB当保证）。全float32，无AMP；TF32/确定性配置在工程前明确并冻结，不能声称原作者版本环境已相同。输入全部float32同时驻RAM约7,080,364,460 B/worker；可仅缓存TRAIN、VAL分record处理，无磁盘特征cache。9模型VAL float64预测211,323,240 B，流式/压缩亦可，但不回传数组。

按声明参数、Adam两矩、CURRENT+SELECTED+一个原子写副本和每状态1MiB额外保守计算，9fit状态上界3,656,521,008 B（约3.406GiB），新root候选8GiB，持续保留SATA64GiB，旧资产不删除/搬走。原HQ每10轮保存100份含Adam权重会造成数十GB，故采用有界状态保留与完整标量轨迹；旧文件不存在覆盖或清理需求。最终权重/优化器/统计/a,b/预测数组都留2203，只镜像许可、源路径/身份、配置、汇总表/图与轻量日志。

本轮无NN，因此**没有实测吞吐、峰VRAM、worker-h或队列wall承诺**。静态B64的8层单份attention矩阵占HQ320约400MiB/DECAF224约196MiB，单份FF1024激活约640/448MiB，尚未包含QKV、dropout、反向、workspace和forecaster，不能把它们相加当峰值。[ACTIVATION_COMPONENTS.csv](metadata_v01/ACTIVATION_COMPONENTS.csv)。后续获具体矩阵决定后，有限工程验证需覆盖同值模型映射、真实shape的前向/损失/梯度、预测缓存等价、teacher与部署入口隔离和保存状态；记录工程额外成本，再定真实运行时限。不得在本准备阶段自行跑pilot，也不沿用D33错误吞吐外推。

## 审核结论与下一动作

本轮技术准备支持三个不可合并角色、两种可执行语义及统一评分的坐标可行性，结论为 **PASS_WITH_LIMITATIONS（仅准备）**：参数是静态公式，模型数值等价、实际归一化统计、常量窗、工程资源和运行时长未验证。执行源只能做metadata/selftest/deployment几何，不能launch训练。[REVIEW.md](REVIEW.md)与[INTERFACE_CANDIDATE.json](INTERFACE_CANDIDATE.json)给出正式实现前的具体接口。

待协调审定首选B、HQ固定末轮/DECAF部署选点及TRAIN尺度校准后实现一次唯一矩阵；不再开另一套10秒/lag32/独立256维对照。论文原split/处理、500ms/回授、HQ代码许可、反复开发VAL和缺少独立test仍是限制。强方法复现本身不是新算法，完整DECAF收益也不能预先保证；性能和创新目标仍未完成。
