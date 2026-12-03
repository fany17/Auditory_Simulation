# D43：同一 Sea-Wave Small 的完整群体微调

2026-12-03。依据用户持续goal、既有公开数据/2203算力授权及D42结果前记录的baseline gap，**批准唯一三fit实现、冻结后正式训练与VAL评价**，无需用户重复许可。接口与预算已实际读完：POPULATION_FT_INTERFACE.md SHA34d0b92a9ba058e416ae7601586157919ce9e4fddf2344846195632b58a79fdd；数学直接沿已审计D27，具体代码一次实际核对即启动，不能停在方案或smoke。

## 问题和不可变条件

补全D27缺少的population global FT，判断群体适配是否改善已实现共享initial。同三个初始SELECTED（seed1024/2026/31415，原epoch76/76/103），不得重训initial、用个人模型代替或按旧test挑预算。原426 TRAIN/70人、49 VAL/49人、TRAIN channel统计及752块评分支持全部不变。旧test_seen/test_heldout与外部数组继续关闭；D39–D42原结果封存。

这是论文描述与已验证D27算子之间的群体适配，公开仓库没有完整群体入口，不声称逐项原论文复现。Small 150433参数/249点感受野，训练dropout .65；record局部512点/hop6、B8、原排序顺序和尾批1，不跨record建窗，不物化全窗。目标严格为原D27的0.8 batch_MSE+0.2 author negative Pearson，保留eps1e−5的既有公式，不新换目标/标准化/时间权限。原单GPU作者FT DataLoader无shuffle；不因扩成群体新增shuffle分支。

AdamW lr1e−5、基础wd.01；原CyclicLRWithRestarts(restart10,t_mult1.2,cosine,min_lr1e−7)与完整状态沿用，epoch_size=4,013,433。WD随eta和批量/epoch_size/restart_period缩放，不称固定.01。每轮501,680次更新，每轮2,054,877,696目标呈现/24,296,154唯一目标坐标；972尾点按原窗口取整保留未覆盖事实，不补padding或删样本。

## 唯一选点与科学上限

- 每seed必须先−1完整VAL，逐块r/MSE对照其原D27 initial参考，保持同GPU精度/CORE4096/halo124；该必需起点是正式流程，不另做共享VAL pilot。起点校验失败时先停止该fit并定位，不能跳过或改变既有数值门。
- 上限严格30个完整epoch（0…29），patience5。每完整轮按固定49人先块后人宏r严格增加才更新best；相等保持原best，不以MSE/人/story挑点。允许最终selected=−1，保留起点、best、last全部指标及完整实际轨迹，不能把有−1选择保护的VAL非负差当无偏泛化。
- 完整硬上限45,151,200 optimizer updates、三seed最多93次VAL（含−1），69,936次连续前向/289,173,177输入sample-times。至少5轮早停也是真实约752.5万更新，不缩预算成smoke，不因阴性扩大轮次/lr/loss/lag网格。
- 只这三个群体fit。对照沿同协议三initial与已有共享T指标，明确已有个人C6属于不同适配/成本。暂不增加个人再微调、ensemble权重搜索、外部/heldout新评价或任何新架构。

## 执行与恢复

新独立根建议/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_population_finetuning_20261203；Windows population_finetuning/run01仅轻量。冻结实际runtime/作者依赖、输入历史stamp、三个起点byte身份、协议和现有恢复证据。复用已验证Signals/Windows、loss/scheduler/连续评分/原子checkpoint算子，避免为同算子重写或重跑工程。

仅新增必要**纯合成/元数据**检查：全501681项scheduler步表的边界与恢复下一次调度、原子保存/恢复游标、跨record和末批索引。无真实TRAIN pilot/额外优化更新；新真实计算从各fit必需−1开始。源核对通过即正式，不再加多轮许可清单。保持loss/必要梯度有限性守护，出现真实数值故障保留源/失败/进程真实退出后定位，不静默修值或重启。

CURRENT沿网络、Adam、scheduler全部字段、全部RNG、epoch/next_step、partial轨迹、best/stale和累计访问/成本原子保存，间隔2048 committed updates及轮末。显式区分next-epoch游标与last_completed_epoch/history，停止后不得将未执行轮写成已完成。SELECTED只能部署，不能当恢复；恢复只限原CURRENT/同协议/原进程确已退出。中断未持久化更新单列attempt成本，无法精确观测的未提交尾段记范围/未知，不编造成零或精确计数。无自动无限重试、覆盖原历史或改科学上限。

## 资源和账本

采纳实测依据与保护上限：每worker4CPU、CUDA12GiB/RSS8GiB；两GPU各一fit，待自身身份与完整426+49缓存已载入、实际正式更新至少100步且无失败，再按资源准入第三fit（固定剩余seed），最多三并发。扩并发不读中途分数；同卡两个worker的24GiB总cap和实际至少4GiB空闲、无外来计算进程、全部RSS与磁盘边界均检查。原完整缓存约7,080,364,460B/6.594GiB，旧同缓存initial实测reserved7.875GB，仅可行性依据，不称新FT峰已测。

每fit240小时、queue504小时为保护界而非ETA；若资源不足保留pending或报告明确原因，不偷减训练。根512MiB、SATA至少64GiB余量，旧数据/权重/资料不删。CURRENT单份估7.22MB、允许16MiB，原子临时副本也记账；如果真实超估先保留证据，不通过删除旧文件凑预算。仅需三SELECTED/三FINAL及恢复状态、逐epoch标量、可选selected VAL物理预测，参数/数组始终留2203。

历史匹配个人FT的0.015467秒/步投影上限193.990 worker小时不是新群体测速/日历承诺；据正式实际进度更新成本，完整披露initial继承、所有更新/重复呈现/验证/保存/恢复尝试与并发。最终逐seed/逐人/逐块、best/last/−1与失败限制、独立已存证据及选中/末轮实际评分核验、完整中文报告与提交推送。独立核验具体源/预算在结果前冻结，不重复全部训练。

D42已完整收束；D43结果无论正负不冒称SOTA或goal完成。源码与必要检查就绪后由协调一次集中放行原唯一队列，执行者立即运行并按异常/阶段/结果汇报。
