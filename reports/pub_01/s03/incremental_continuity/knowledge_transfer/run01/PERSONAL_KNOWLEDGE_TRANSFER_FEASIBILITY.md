# 个人强ETW9知识转移：唯一元数据事实与条件预算

2026-12-04；PUB-01-S03_SS07。按[唯一scope](COORDINATOR_NEXT_SCOPE.md)，仅既有JSON/源码/stat，0数组或header解码、0权重/规范/仿射数值读取、0NN/fit/新评分。**接口可实施，但当前磁盘不满足完整准入；没有生成教师或启动294fit。** D49原包/报告/图不改。

## 1. 同一教师的缓存身份

D31的305个人TRAIN记录逐record/person/phase/commonN与D29 INPUTS完全相同，仍原49人、17,232,052点。915条seed×record缓存四列确为`[T,W,target,EEG_TRAIN_normalized_power]`：只第0/1列是两专家，不能把第3列功率当teacher。1830个wave/mask容器共1,706,207,388B。当前每个stamp均等于D32当时实际校验原SHA后保存的stamp，且D32 assets的SHA与D31manifest一致；本轮未重hash或解码这些载荷。

每条cache的T_weight/W_weight与D30完整model描述逐字段相等；D30协议又与D46固定来源pin相同。294个个人selected的原路径/SHA/seed/person/选中epoch同时对上D29/D27原COMPLETED（小JSON本轮核SHA）。weight描述里的record是该人的VAL模型索引，不应误接成TRAIN记录名；TRAIN记录由外层row键join，T保留原full phase252454及其offset。当前T/W权重文件只stat、未重hash内容；复用论据是已存输出的可信SHA/stamp及原生成模型链，不能将此说成本轮再次全权重/全EEG核验。

D46的旧T/W物理VAL缓存沿D30相同selected模型链，个人E来自D45selected、固定D44规范和perseed旧a,b。故目标教师仍是**个人**ETW9=(T3+W3+E3)/3，非D49共享教师，也不因旧external的EW6结果换teacher。本轮只核metadata，没有打开任何旧seen/heldout/ds信号或重算其性能。

## 2. E TRAIN缺口与最小新增推理

D45共147个selected，139个不同weight SHA；其中11项−1与对应D44共享起点逐SHA相同。它们保留全部逻辑teacher成员，但可按record段复用同权重D44 `SELECTED_TRAIN_FUSED.npy`，不是删除seed或按结果换teacher。每段commonN/target路径已核一致；旧FP64值已逆norm、尚未affine，只加同seed旧a,b一次。其余136项在各自D45 fit目录未持久canonical TRAIN预测，需一次合法1920真尾部署；不拿VAL bank冒充TRAIN。

|E TRAIN口径|model-record|真实1920输入窗|record-B8 calls|输入时点|
|---|---:|---:|---:|---:|
|完整147成员逻辑预算|915|27474|3786|52750080|
|11项−1既有cache复用，0新NN|58|1749|241|3358080|
|真正需新增E推理|857|25725|3545|49392000|

raw预测计算可按`(weight SHA, record, 原规范/部署坐标)`去重，但teacher平均始终保留三seed×三类的固定成员权重；139个全体unique SHA中，三个共享起点本次不需E NN，需新NN的是136个学习后权重。T/W新NN均0。每record流式累加即可，不新增完整T/W/E三seed中间cache。只保留flat q FP64+bool mask：payload 155,088,468B，另两个NPY header各128B，总155,088,724B；不是把已有1.7GB四列cache复制一遍。

原D31 mask的整record有效点17,216,606，学生窗口并集17,097,600，辅助有效并集17,097,271。每全49人一pass原PCC 33,609,600次点呈现，辅助33,609,271；两者差329，原PCC不裁端点。G/D同辅助mask，无效占位不得当标签或先NaN乘0。

## 3. 固定部署坐标的表达式（尚非正式loss决定）

令网络fused原输出为u，D44原envelope norm为μ、σ，旧perseed TRAIN正仿射为a_s>0、b_s。原D45链严格是：

`u → z=σu+μ（未affine物理值） → p=a_s z+b_s（固定部署物理值）`。

原target为y，固定个人教师物理均值为q；定义 `y_n=(y−μ)/σ`、`q_n=(q−μ)/σ`、`v=(p−μ)/σ=a_s u+c_s`，其中 `c_s=(a_s μ+b_s−μ)/σ`。

若沿D49的0.1**原norm单位**，唯一条件表达式可写：

- G：`L_P(u,y_n)+0.1 MSE_mask(v,y_n)`。
- D：`L_P(u,y_n)+0.1[0.5 MSE_mask(v,y_n)+0.5 MSE_mask(v,q_n)]`。

其物理等价形式是 `MSE(v,y_n)=MSE(p,y)/σ²`，soft项同理；不是再对p或q应用a,b。若正式决定反而选择literal `0.1 MSE(p,y)`，则原norm表达式必须乘σ²，不能把不同单位下同名0.1混成同一目标。另一个恒等式为 `MSE(p,y)=(a_sσ)² MSE(u,(y−a_sμ−b_s)/(a_sσ))`；不能漏a_s²。这里仅推导、未读取μ/σ/a/b数值、未拟合或按成绩选择单位，确切正式定义留协调决定。

原三头平滑PCC仍在raw u及原y_n上计算，不能因理想Pearson正仿射不变就把a,b移入含ε的原loss。规范来源仍原EEG norm2ed88be6…、D44target normfe09c318…，affine三份均为D45inherit所指D44原SHA；当前stamp与既有可信描述相同，0个人/VAL新标定。新学生从共享D44起点训练；旧D45个人E同时是PCC-only控制和teacher的一部分，不是独立新训练两次。

## 4. 一对G/D×3seed×49人的条件成本

只计这一294fit角色，不加入teacher或loss比例网格。沿原D45的30秒/hop15秒、同305顺序/SeedSequence、lr3e−5、21轮cap/pat5/必须−1、每fit仅本人VAL按块均r严格选点、最终49人等权宏r汇总（原D45实际源码口径）；旧PCC-only147项直接复用，0真实工程。以下都是上限或投影，**未执行**。

|预算项|值|
|---|---:|
|每全49人一pass 窗/更新|17505 / 2221|
|294fit 21轮更新上限|279,846|
|TRAIN窗/原PCC点呈现上限|2,205,630 / 4,234,809,600|
|共同辅助有效呈现上限|4,234,768,146|
|逐epoch VAL model-record / calls|6,174 / 26,712|
|逐epoch VAL 窗/输入时点|196,560 / 377,395,200|
|−1 NN、额外selected/last NN、新OLS|0 / 0 / 0|

−1应沿既有D44 raw三头cache与同a,b桥接，可复用147个唯一seed/person起点证据供两角色，不额外做整轮预测。selected/last沿同次每epoch三头cache保存；两个新三seed系统只均值同固定尺度selected，0权重搜索。

继承D45个人E已经实际80,729更新、8321.239795 worker秒，是教师E与旧控制共用的同一批fit，不能双计。另有D44共享E、D27/D29共享/个人T/W、D31旧TRAIN提取及Ccap/规范/缓存费用，仍沿原报告/账本承担；本轮0新T/W NN不等于这些训练/缓存免费，未重做其历史账本或把48人旧seen成本当49人总成本。

按旧147人每人实测`worker wall/updates`线性投影本轮两组21轮上限约29535.580624 worker秒；它包含原loader/VAL/checkpoint路径，不是GPU纯计算、队列wall或新MSE目标实测ETA。按已存D47相同模型/部署的计时只投影新增E forward约16.714386秒、载入约1.504887秒（保守按139个全unique估算，含3个无需新NN共享源）；不含EEG I/O、T/W cache读取、混合、q写入/验证，不能拿这两个小项承诺完整teacher耗时。旧test数组及成绩未用于新选点。

## 5. 真实容量是当前阻断

实测时点2026-12-04T01:38:03Z（北京时间09:38:03），B/H不同设备，H不能用B的空闲数冒充。

|位置|free B|64GiB reserve后可新增B|旧D45边界forecast可准入|
|---|---:|---:|---|
|B /sata5…|69,353,635,840|634,159,104|否|
|H /home…|80,007,168|-68,639,469,568|否|

按旧D45 CURRENT24MiB、selected/final各4MiB、294项全留存、四VAL banks/项、8并发原子临时、q+mask、两ensemble与128MiB轻量余量，完整forecast为 **12,140,058,148B**。这是储存边界，不是更新预算或新增科学角色。即改用D49较紧16/3/3MiB条件边界（未冻结）也需 **8,981,747,236B**，仍远大于B的634MB余量。原D45实际最大CURRENT 10,248,877B、model 2,545,827B；各bank的header/ZIP开销由既有stat为274B，forecast并非仅拿模型参数字节代替全部保存空间。

|完整forecast组成（旧D45边界）|B|
|---|---:|
|teacher_FP64_q_and_bool_mask|155,088,724|
|all294_CURRENT_selected_final|9,865,003,008|
|four_VAL_banks_all294|1,690,908,144|
|concurrent8_CURRENT_model_temporaries|234,881,024|
|concurrent8_VAL_bank_temporaries|12,966,032|
|two_fixed_student_E3_ensemble_fused|46,993,488|
|lightweight_trajectory_source_header_margin|134,217,728|

没有删除、搬移或复制旧资产，没有放宽64GiB保护，没有尝试在H落大文件或凭另一盘空闲声称可写。**资源准入不成立；本metadata不能授权teacher/294fit，需协调先决定实际容量处置或其他有界可执行范围。** 不借本次阻断改变科学split/teacher/旧证据。

教师仍是同TRAIN fitted且已沿旧VAL选checkpoint，非OOF；T/W halo与E全局/真尾输入可包含学生crop外EEG。既有个人ETW9 r.247049686683与个人E3 .229735393058的差距是提案依据，不是成功可压缩的证据。今后必须超过匹配G与原个人E，并面对原T/W/C6/ETW9的明确性能门；当前不再打开旧seen/heldout/ds来补阳性，普通个人化/蒸馏也不称创新/SOTA。

来源与真实执行：本轮[机器JSON](PERSONAL_KNOWLEDGE_TRANSFER_FEASIBILITY_V01.json)、[真实EXIT](PERSONAL_METADATA_EXIT_V01.json)、[stdout](PERSONAL_METADATA_V01.log)；JSON内逐record/weight/原source pin可查。元数据源码`pub_01_s03_ss07_personal_knowledge_transfer_metadata.py`只stdlib，不import旧科学模块。执行PID3721238/UID1012/startticks162056057，truePopen.EXIT0，0.5647943199146539秒；0科研array/header/权重/系数解码、0NN/fit/新评分。本稿及本轮metadata在D49封存快照之后，不能为纳入这些未来准备而重建D49旧包。
