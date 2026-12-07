# 群体微调：唯一可执行接口及真实成本准备

2026-12-03。**仅源码、既有JSON与文件大小核算，0新数组/NN/权重解码/fit**。D42完整结果与归档已封存，不以旧test/外部成绩选参数。本稿落实[协调预先范围](COORDINATOR_BASELINE_GAP.md)；正式训练尚未启动，等待据实际入口冻结并核对一次，不需要用户重复许可。

## 一个方案：D27论文适配FT算子的群体版本

复用三份原initial SELECTED（1024/2026/31415各epoch76/76/103；路径及原SHA见[预算](POPULATION_FT_FEASIBILITY.json)），不加载个人权重、不重训initial。原426 TRAIN/70人、49 VAL/49人，原TRAIN统计及752块mask均不变。Small 64→32、20层、周期5、249点感受野，150433参数。群体训练建议继承已核D27 FT：512点/hop6/B8，lr1e−5、AdamW基础wd .01、训练dropout .65、30轮上限/patience5；推理eval关闭dropout。无新结构、loss或lag搜索。

目标严格为 `0.8*batch_MSE + 0.2*author_negative_mean_Pearson`，直接调用原model.objective的FT分支，保留作者Pearson数值公式，不擅自换成新的clamp或逐人加权目标。每record局部切窗、原record排序和顺序批次，跨record批只拼窗而不跨边界建窗；原尾批保留。此处是**与D27一致的群体FT适配**：公开树缺完整群体入口，论文/作者个人代码在损失权重、hop整数化、上限/早停上不一致，不能称逐项原法复现。训练按窗数权重而VAL按人宏r，这一差异明确保留。

调度直接沿作者CyclicLRWithRestarts，restart10、t_mult1.2、cosine/min_lr1e−7，epoch_size改为真实4,013,433窗。每epoch开始sched.step（内部先batch_step），每次optimizer.step后sched.batch_step；weight decay同时乘eta和sqrt(B/(epoch_size*restart_period))，因此不是每步固定.01。初始epoch的最大WD约4.465e−6（由公式计算，不是新训练观测），随重启周期变化。

## 入口改动与证据

| 现有源码接口 | 最小群体入口适配 |
|---|---|
| [data.Signals / Windows](../../../../../../scripts/pub_01_s03_ss07_seawave_seen_data.py) | 沿原TRAIN规范、GPU整record缓存及unfold视图；实际allowlist严格426/49，不调用旧test/外部。 |
| [model.objective / scheduler / continuous](../../../../../../scripts/pub_01_s03_ss07_seawave_seen_model.py) | 数学原样复用；CORE4096/halo124连续物理输出不改，无预测Hann混合，评分仍原Hann共同支持mask。 |
| [train.fit / score / save_boundary / recover](../../../../../../scripts/pub_01_s03_ss07_seawave_seen_train.py) | 不能直接传initial冒充群体FT：新显式population阶段，加载selected、用FT设置、全426训练、全49验证，独立新根与协议。 |

三fit各自必须先−1评价并保留起点，随后每完整轮按49人先块后人宏r严格大于才更新SELECTED，patience5；不按MSE/人/story挑点。每轮和最终−1/最佳/末轮指标、逐人/块/更新/时间都留，CURRENT终态游标使用下一epoch/step0。选中可为−1，不据此重开试验；训练与原始FT目标均完整记录。

保存沿原子临时文件+fsync+replace。CURRENT须有网络、Adam、作者scheduler全部字段、Python/NumPy/Torch/CUDA RNG、epoch/next_step、当前轮加权轨迹、best/stale及累计成本/访问清单；只允许同协议CURRENT边界续训，不从SELECTED当恢复。旧D27与D33已验证W的恢复路径，但**新501680步几何的恢复尚未实测**，后续只能做必要纯合成调度/保存游标检查，实际中断未提交的至多2048步须单列attempt成本，不假定已完成。新启动/恢复均先核PID/UID/ticks和前进程退出，不自动重训覆盖。

## 科学计算上限与内存

| 项目 | 明确预算 |
|---|---:|
| 每轮监督窗 / 更新 / 尾批 | 4,013,433 / 501,680 / 1 |
| 每轮唯一目标坐标 / 目标总呈现 | 24,296,154 / 2,054,877,696 |
| 未入完整窗的原TRAIN尾点 | 972（原迭代器既有取整，不擅自补padding） |
| 三seed×30轮科学更新上限 | 45,151,200 |
| −1+最多30轮，三seed验证次数 | 93 |
| 每次49记录连续VAL调用 / 输入点时刻 | 752 / 3,109,389 |
| 全验证调用 / 输入点上限 | 69,936 / 289,173,177 |

规范后TRAIN FP32 EEG+target 6,317,252,760B；VAL 763,111,700B，若两者常驻每worker合计7,080,364,460B=6.594GiB。Windows.unfold为原tensor视图，不物化526,048,690,176B的全窗口输入。原initial整426/49缓存实际CUDA reserved峰7,874,805,760B，可作可行性依据；新B8/512/.65激活峰**尚未实测**，不以旧个人199MB峰当全群体峰。建议每worker CUDA12GiB/RSS8GiB、四CPU；先两卡各一fit，再仅依资源和正式更新准入第三fit，同卡两worker24GiB cap低于L40 46,068MiB，至少留4GiB余量，不据中途分数扩并发。

磁盘只落恢复/选中/末轮权重、轻量轨迹及可选三条全VAL物理波形。原CURRENT约2.917MB，但新scheduler有501,681个Python float increments，单浮点pickle载荷约4.515MB，按旧状态差量CURRENT估约7.219MB，非实测。建议16MiB单CURRENT预算、三CURRENT+三原子临时共96MiB；三SELECTED/FINAL合计3,864,186B，可选三seed FP64 VAL波形70,441,080B，其余表与缓存manifest留余量，根512MiB足够。不落normalized EEG或全窗，不删除旧资料。当前SATA保留64GiB后约10.598GB可增量，远超此根上界。

## 真实成本及运行边界

147个旧个人FT是匹配B8/512算子的实测参照：18,290,061更新、282,897.005 worker秒，含旧验证/保存/初始化与当时并发，平均0.0154673秒/步；原initial的B32/320不同，不能替代此参照。按该比率，上限45,151,200步约**193.990 worker小时**，三seed分别约64.620/64.127/65.255小时，旧各fit比率范围投影183.035–207.178小时；这是历史线性预算，**不是新群体训练测速、日历ETA或统计置信区间**。每轮参考约7759.6秒；patience5含起点意味着全三seed最少也可能7,525,200步，实际结束前不承诺早停节省多少。

新全49验证频率、GPU常驻数据、三并发竞争及scheduler序列化均与个人任务不同，需以后按真实进度更新成本，不能把0.015秒当硬超时。建议正式保护界每fit240小时、queue504小时（均非预计耗时），以避免24小时上限错误杀死合法完整轮；资源/失败立即留真实Popen.wait EXIT、身份和原因。是否采用这些资源保护参数由协调在具体源/冻结协议一次核对，不改变30轮科学上限。

结论：可按一个新population入口补全共享强基线，所需新优化最高约4515万步，计算成本显著；没有证据预言必提升，也不把基线补全称方法创新。原C6与三initial可作同VAL固定参照，旧test/外部保持关闭。后续若要执行，先冻结唯一三fit及必要保存/合成检查，再正式运行，不做短预算smoke替代。
