# D34 有界工程 V01 实测与局部待修项

2026-12-02。2203新根 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202`。V01四源/31项依赖在实际开始前绑定，[工程协议](engineering_v01/ENGINEERING_PROTOCOL_V01.json) SHA `8ff440754298c1efd0695744fa53634310dee9cfccb4576e3000bb28bb2617f5`。原input_v01/状态/回执保留，不覆盖。工程不是正式模型起点。

实际supervisor3428127/UID1012/startticks146998118；worker3428131/UID1012/startticks146998121，CPU0–3、指定L40。worker真实Popen.wait退出0/19.023315秒，supervisor成功，worker科学阶段wall17.015270秒/CPU12.559714秒。仅426 TRAIN统计/数组，VAL/旧test/外部均0。全部源EEG与目标dtype实读为float64，各426记录，统计保留float64运算再在模型入口转换float32；原数据未写入。TRAIN mean/std参数、checkpoint都只在2203。

同权重合成结果：HQ初始化state逐值相同；输出/loss差0，输入梯度最大差1.02445e−8，全部参数梯度最大差2.38419e−7，均在事先记录的float32门内。DECAF原生重解过去EEG与缓存复用输出差0、反转显式接口差0、匹配初始EEG state精确相同、当前输出差0。常量目标测试loss/gradient有限，但该测试不足以覆盖“预测常量、目标非恒定”的原PCC梯度，见下方修正项。

| 真实TRAIN工程角色 | 更新/B/长度 | 稳态NN秒（第2–4步） | GPU峰分配/保留 B | 梯度非None参数 |
| --- | --- | --- | --- | ---: |
| HQ | 4/64/320 | .091536/.090050/.094970 | 2842576384 / 2910846976 | 11094273 |
| DECAF EEG | 4/64/224 | .056877/.056481/.057083 | 1840520192 / 2034237440 | 11085057 |
| DECAF full | 4/64/224 | .061006/.060412/.062089 | 1950238208 / 2107637760 | 11330466 |

全部实际TRAIN optimizer更新正好12。峰RSS14,824,452,096 B；其中包含426 mmap输入驻留及工程对照，不拿单个模型的ru_maxrss当独立增量。4步仅为有限资源/梯度工程，不能保证数小时实际吞吐或验证成本。正式运行时限仍需结合真实validation shape合成测量与保守余量一次冻结。

每角色在第2步实际写状态，再新建网络/Adam并加载，model/optimizer/调度、RNG、order/cursor的保存/载入值逐值相同；**未验证重启后新一步轨迹，所有角色fresh-start-only**，命令入口在科学import前拒绝resume。中断须报告协调，不自动重训。工程权重不得成为正式初始值。

## 协调发现的局部loss语义

V01把预测或目标中心方差为0时的r用where替换为常数0。对于DECAF原本两平方和各加1e−8的光滑公式，预测常量/目标非恒定时r值虽为0，仍有有效Pearson梯度；V01会错误清掉该梯度。原成功回执只证明既定有限工程通过，**不能据此宣称全部退化训练语义与作者等价**。

正式版将保留DECAF原平滑公式及其梯度，把评分退化规则与TRAIN loss分开。另用纯合成常量预测/非恒定目标及固定作者loss核输出/梯度，0新真实TRAIN optimizer更新。HQ开方0的必要防护独立说明。原V01源/回执保留，此局部修正不扩大或重跑12更新工程。

后续修正已实际完成：[loss_correction_v02/COMPLETED.json](loss_correction_v02/COMPLETED.json)四种case loss差全0，最大梯度差5.82e−11；常量预测/非恒定目标梯度与作者差0，保留有用梯度。真实Popen.wait退出0，0实际数组/optimizer更新。HQ零范数有限极限另列，原V01未被改写成全退化语义通过。实际正式配置见[FORMAL_PLAN.md](FORMAL_PLAN.md)。
