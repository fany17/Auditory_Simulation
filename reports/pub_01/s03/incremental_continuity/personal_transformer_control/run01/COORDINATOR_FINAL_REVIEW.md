# D29 协调独立审阅

日期：2026-11-30。范围为已冻结 D29 个人 Transformer 强对照；SS07 与持续研究目标未完成。

本轮数值结果可靠，但没有超过个人 Sea-Wave。Technical **PASS**；本轮对照交付 **PASS_WITH_LIMITATIONS**；对“优于个人 Sea-Wave”的性能假说 **NO_GAIN**；Parent consistency **PASS**。这些判断不等于 SOTA、连续机制成立或 ICML/NeurIPS 投稿证据充分。

## 已核验结果

全部结果均为原49名已见被试、每人一条开发 VAL 记录、每 seed 原752个60秒块，先块内评分、再个人宏平均、最后三 seed 平均。开发 VAL 已被反复查看且用于个人选点。

| 方法 | Pearson r | MSE |
|---|---:|---:|
| 共享 Transformer FT+Ccap | 0.182339940 | 0.242378889 |
| 个人 Transformer FT+Ccap | 0.214140595 | 0.243423110 |
| 个人 Sea-Wave | 0.216585948 | 0.238145332 |

个人 Transformer 相对共享起点的 r 增加 **0.031800655**，MSE 增加0.001044221；相对个人 Sea-Wave 的 r 差 **−0.002445354**，MSE差 **+0.005277778**。三个 seed 的个人 Transformer r 分别为0.212556728、0.215505765、0.214359291，均低于对应 Sea-Wave。r的增加不是分类准确率增加。

## 证据与覆盖

| 要求 | 实际证据与结论 |
|---|---|
| 完整训练矩阵与真实退出 | 147个fit全部完成，原队列已退出，147个监护进程保存真实Popen.wait退出0；不存在失败回执。未重启已完成训练。 |
| 来源、起点、个人数据和选择 | [保存证据审计](saved_audit_v01/SAVED_EVIDENCE_AUDIT.json)独立检查147项、1400个起点/epoch行、294个最终权重文件绑定、全部个人TRAIN顺序和原VAL。严格更高r才更新，epoch−1回退保留，8项实际选中原起点。 |
| 预算、早停、优化器状态 | 1253个完整epoch，9,240,069次更新；147项均按patience5停止，实际5–17轮，没有靠追加预算追分。每份CURRENT的166项Adam计数与实际更新、终态游标/RNG材料一致。尚未执行过故障恢复。 |
| 实际权重→原始EEG→评分 | [v02完整复算](coordinator_full_replay_v02/COMPLETED.json)覆盖147份选中权重、147条完整VAL记录、2256个块；直接functional实现原Transformer，独立NumPy计算Ccap、Hann和评分，不导入D29训练/loader/评分函数。 |
| 数值一致性 | v02块r最大绝对差2.7755575615628914e−16，MSE最大差3.3306690738754696e−16，全部通过原1e−4块门；总体r/MSE与生产报告完全一致。 |
| 模型实现自检 | 原模型类仅用于合成输入参照；修正后的直接functional实现在B1/B64的latent/head最大误差均为0，保留原1e−6门。 |
| 图表核对 | 协调实际查看report01前三图及diagnostics_v01图4、图5排版V02；总体排序、个体差异、选中轮次、固定49人轨迹及story混杂说明与标量证据一致。 |

保存证据审计包括133775次检查尝试（其中2项是预期拒绝反例），没有模型实例化或信号读取。其“raw_to_prediction_replay_performed=false”只描述该审计本身；原始信号数值复算由随后完成的协调v02提供，不应将两种证据混为一项。

## 独立复算的实现修正与来源

v01在真实EEG推理前即未通过B64合成检查，已保留[真实失败与退出](coordinator_full_replay_v01/EXIT.json)及[原源码](coordinator_full_replay_v01/SOURCE.py)。诊断确认最终Linear的输入数值/stride、weight和bias数值完全相同，但普通Tensor和nn.Parameter触发的计算路径不同：latent最大差3.814697265625e−6，head最大差6.103515625e−5。[隔离诊断](coordinator_full_replay_v01/OUTPUT_LINEAR_DIAGNOSTIC.json)中将同值weight/bias包装回Parameter后差值为0。

v02仅让独立functional推理保留原nn.Parameter派发元数据，全程仍使用no_grad，无optimizer。没有修改D29权重、训练、读出系数、评分、输入或任何容差。原v01失败不覆盖、不改为成功；v01没有产生真实EEG分数。v02[真实监护退出](coordinator_full_replay_v02/EXIT.json)为0。

两个SHA分别对应不同对象，不能误读为执行中源漂移：

| SHA | 对象与用途 |
|---|---|
| a9d8cc853a895cf2709eb0fcdfaf6d7fee71730be6a69c8cbe672fd5c8a301f7 | 本轮独立v02 runner；STARTED/COMPLETED中的source_sha256。服务器文件COORDINATOR_FULL_REPLAY_V02_20261130.py。 |
| 201bf542823d4733fe81a7938a9508ada90b37c677dc46097389f893537dbea3 | 原pub_01_s03_method_models.py模型定义，已由INPUTS.assets绑定；FUNCTIONAL_CHECK中的source_sha256，合成参照来源。 |

## 成本和解释边界

本轮训练实际呈现73,914,882个512点片段、37,844,419,584个nominal目标点、37,842,449,906个有效目标点，重叠呈现不是新增独立样本。训练前继承了原三seed的对比预训练、读出与共享FT，合计3,081,065次不同阶段的optimizer更新，另有27次Ccap岭解；不能把这些成本写成零，也不能将不同阶段的更新直接视作同一计算单位。

v02复算另计100,524个native窗（91,500有效窗，其余padding）、1572次真实forward、130个合成窗；wall48.1299秒、CPU137.0298秒，0训练更新。v01监护wall3.8658秒，原合成检查130窗；随后三个定位诊断分别使用2、128、128个合成encoder输入窗，最后一项另有3次输出Linear调用。定位诊断未单独测量CPU/wall，不能把这项缺失当作零。没有重复完整真实EEG复算。

两方案匹配了本轮个人数据、监督几何、最大更新规则和个人选点，但参数量、原预训练、dropout、固定Ccap及时间权限不同。Transformer可使用最多±190点，Sea-Wave为±124点；不能将差异归因于纯架构、纯连续机制或声称总计算量完全相等。

## 最终图文审阅

协调已逐段读取执行端的[完整中文REPORT](REPORT.md)、[三级验收REVIEW](REVIEW.md)及[NEXT_EXPERIMENT](NEXT_EXPERIMENT.md)，并与上表、实际审计回执和五张图核对。三seed的r/MSE、139项改善与8项原点回退、五story方向、实际早停与继承成本均与已核验标量一致。正文明确保留反复使用开发VAL、按r选点不保证MSE、人员/story混杂和时间权限差异；没有把技术通过、普通集成或局部优势写成SOTA。图文科学审阅PASS_WITH_LIMITATIONS；后续HTML归档只负责展示与材料索引，不增加科学证据。

## 后续判断

按人先平均三seed，20/49人的Transformer r高于Sea-Wave。两个podcast条件下Transformer较好，其余三个story条件下较差；人、story、类型及TRAIN来源重叠混杂，不能证明域泛化机制。147项训练损失均下降、末轮较选中轮平均低0.012410且34项末轮低于共享起点，但选点规则本身使best−last非负，不能据此单独确诊参数漂移。

因此不直接扩大到294项收缩训练。下一步优先将“模型是否存在可用互补”与“普通多seed平均收益”区分：先明确固定融合及同架构控制的前瞻矩阵，任何融合权重、人群或阈值均不得根据本轮VAL追选。相对L2-SP保留为待比较的有界假说，需说明精确定义和尺度依据。

L2-SP本身是既有迁移正则思想，不能当作方法创新；参见[原始论文](https://arxiv.org/abs/1802.01483)。时间先验与神经估计的动态融合也已有[DECAF](https://arxiv.org/abs/2602.19395)等工作。未来若研究连续可靠性融合，仍需证明相对静态融合、同容量控制、连续信息消融和独立泛化的额外价值。当前结果不足以支持SOTA或论文接收结论，持续目标保持ACTIVE。
