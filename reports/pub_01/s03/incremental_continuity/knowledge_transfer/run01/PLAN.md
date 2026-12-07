# D49 固定九专家到单 L_E 的知识转移

2026-12-04。所属 PUB-01-S03_SS07；患者数据 FORBIDDEN。执行依据是 D48 run01 的[唯一决定](../../shared_long_window_complement/run01/COORDINATOR_NEXT_DECISION.md)和[结果前独立验收范围](../../shared_long_window_complement/run01/COORDINATOR_D49_AUDIT_PLAN.md)。本文件首次落盘时：五运行源和必要纯合成、一次输入 SHA 准入已完成，教师/六学生正式计算尚未启动。后续运行状态另追加，保留本段历史。

## 冻结矩阵

只使用原426 TRAIN、49 VAL；原752块与49人宏 r 完全保留。G/D 各三seed，均原 L_E 的628131参数、原随机初始化和原30秒/hop15秒/B8排列，共60完整轮。每项185160更新，六项1110960更新；无−1候选、无早停、无恢复或自动重试。严格最早最大 VAL fused 宏 r 选点，完整末轮仍保存。

原三头 PCC 记为 L_P。G = L_P + .1 MSE(fused,y)；D = L_P + .1[.5 MSE(fused,y)+.5 MSE(fused,q)]。三者均原 TRAIN envelope norm 坐标；新增 MSE 只选共同合法 mask 后按整批有效点求均值，原 PCC 仍使用完整1920点。G 只读 mask，不加载 q 数值。原同seed PCC-only D44 作为已完成控制复用，不新训。

教师固定 q=(T3+W3+E3)/3，使用原共享权重和尺度。先用已有缓存完成 T/W/E 各三seed和E3合计7520块的1e−12桥；全部通过才允许新增 W TRAIN 推理。T 按 record 键 join 原phase offset，复用同FT train_latent/P，前4 native窗保留 calibrated-P；E 的旧TRAIN cache已逆norm但未affine，只应用旧a/b一次。W只一次1278 model-record、18528调用、77165193输入时点。0新T/E教师NN、0teacher尺度拟合。每record流式累加，只落一份q FP64与bool mask，不保存完整三seedT/W中间波形。

原正Hann支持全record24275628点；学生每轮辅助有效47396664点呈现，原PCC47397120。六项辅助总17062799040。无效端点q=0且mask=false，在新增损失中先选合法点，不把占位当标签、不做NaN乘0。原49 VAL固定参考只 T3/W3/E3/C6/ETW9；0新增参考NN。旧test_seen/test_heldout/ds004408均关闭。

每个selected一次原426 TRAIN完整部署与正全局OLS，六项共10662调用、77370窗口；FP64原预测保存以供独立OLS，不作VAL/person/story重标定。选中/末轮三头cache、所有60轮轨迹完整保留。固定G3/D3只三seed校准fused等权均值，无权重搜索。

## 实际准备证据

- [PROTOCOL_V01.json](PROTOCOL_V01.json)：SHA `1466c5512aa4cf58036b87b0d73a2065e93d282347c90bb391fa6a8f4161b8b3`，88源/小资产、30份payload逐字节一次SHA、521原EEG/target路径历史stamp均通过。
- [FORMAL_BINDING.json](FORMAL_BINDING.json)：绑定上述protocol和实际pure，SHA `72f429d165645220708f6542bfaa01ec3bdfff2f40b09b9a7f5a28dfe276aa75`。
- [SYNTHETIC_EXIT.json](SYNTHETIC_EXIT.json)：CPU worker3695624/UID1012/startticks160704032，真实Popen.wait EXIT0，1.566090818秒。
- [SYNTHETIC.json](SYNTHETIC.json)：8个B8/B6、G/D、常量/非常量案例，手算有效点梯度最大差1.734723476e−18；异序record/原offset、正Hann与真尾、一次affine及重复应用拒绝、三类等权、原初始化/RNG/排列、原子保存值相等均通过。0真实科研数组、0真实NN/optimizer、0CUDA；保存值相等不宣称恢复连续性。
- [SOURCE_FREEZE_V01.json](SOURCE_FREEZE_V01.json)：原input_v01五源冻结。科学数组、权重、规范和仿射仍仅2203，本地不解码或回传。

服务器唯一根 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_knowledge_transfer_20261204`。代码入口 `input_v01/pub_01_s03_ss07_knowledge_transfer.py`；集中实际执行review与结果前独立audit冻结通过后，唯一 `launch` 顺序为一次teacher→六fit→两固定ensemble。无新增真实工程。

## 资源和判读边界

持久化加原子临时峰预测3576180754B。metadata实测SATA72607457280B，保留64GiB后3887980544B，仅余311799790B；4GiB根cap不是已预留的4GiB空间。launch必须重新满足64GiB+全forecast，运行持续64GiB free、根4GiB及各writer上限。旧资产不复制、不删移；两worker各4核、单卡12GiB CUDA reserved/8GiB RSS、卡至少4GiB空闲，teacher4GiB/2h、fit24h/queue96h均保护界而非ETA。

教师是同TRAIN拟合、经旧VAL选点的in-sample监督，不是OOF。T/W的halo及E全局1920瓦片与学生hop960锚点可带入当前学生crop外信息，故不保证逐点可压缩或相同时间权限。原W教师cuDNN TF32=true，与学生全TF32关闭分开保留。本轮是自写、已有模型上的普通固定知识转移；只能据D对G和旧PCC控制的完整双指标结果判断，不预称新机制、创新或SOTA。已反复开发VAL，全部POST-HOC INTERNAL EXPLORATORY。目标ACTIVE。

## 历史运行态：原唯一队列 ACTIVE（启动快照）

原supervisor PID3696989、UID1012、startticks160744087已启动。7520旧块桥先于任何新NN完成，r/MSE差均0。一次teacher真实退出0，完整426条、18528 W调用与77165193输入时点符合冻结预算，科学wall 122.55788112408482秒、父wait 126.35353982402012秒；0新T/E NN、0训练更新或新标定。

G_seed1024：PID3697666、3050更新；D_seed1024：PID3697667、3050更新；首两项自身身份/四核/各GPU、475记录完整cache和原共同初始化均核一致。此快照未读取中途VAL性能，不等于六项完成或性能提升。后续只依原60轮矩阵自然运行；无恢复、重试或新范围。见[一次启动观察](LAUNCH_OBSERVATION_V01.json)、[教师完成](TEACHER_COMPLETED.json)与[教师真实退出](TEACHER_EXIT.json)。独立终态审计仍待全部真退出，由协调按结果前冻结源码执行。

## 完整终态：D49 原矩阵已结束

六G/D×三seed均60完整轮/185160更新，合计360轮/1110960更新及17062799040辅助有效呈现；全部六worker真实Popen.EXIT0、finalize真实EXIT0、root COMPLETED/EXIT和SUPERVISOR_EXIT齐全。最终性能与限定独立审计见REPORT/REVIEW；原V01审计EXIT1与V02零新增NN续核EXIT0分开保留，原生产和科学预算不变。当前仅收束完整图文/归档，后续新科学矩阵未授权。
