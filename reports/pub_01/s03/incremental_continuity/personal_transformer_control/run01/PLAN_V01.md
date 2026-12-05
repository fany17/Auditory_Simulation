# D29 匹配个人适配的 Transformer 强对照

本轮是 PUB-01-S03_SS07 内补齐个人适配强对照，正式候选仅一个，共三种子 × 49 人 = 147 fit。性能/SOTA 是持续目标，本轮不把个人适配参考称为新方法或 SOTA 结论。D27/D26/D28 冻结，不重复训练；D27 独立复算及当前入口由协调端维护。

## 科学问题及既有证据

D27 Sea-Wave personal 的三种子开发 r 为 0.216585948，其共享 initial 为 0.162819585。原共享 Transformer FT+Ccap 为 0.182339940。D27 个人适配使用每个人自己的 TRAIN 并按其个人 VAL 选点，旧 Transformer 没有这个阶段。当前数字不能区分个人适配、监督目标、训练预算、时间权限及架构的贡献。本轮从现有完整强 Transformer FT+Ccap 出发，在同一批个人 TRAIN 上做同预算规则的个人适配，比较原 752 块上的完整结果。

## 冻结的唯一正式矩阵

| 项目 | 本轮固定值 |
|---|---|
| seed | 1024、2026、31415 |
| 被试 | 原 49 名 VAL 已见被试，清单来自冻结 D27 INVENTORY |
| 训练 | 各自个人 TRAIN，合计 305 条记录，不添加 VAL 或其他人的个人训练记录 |
| 起点 | 同 seed 原完整 Transformer FT 权重，加固定原 Ccap λ=.01、原 TRAIN 统计及正仿射映射 |
| 神经结构 | 原 192 点 Transformer、原全时 LayerNorm、原 head，3,372,617 个可训练参数 |
| Ccap | 当前 latent1536 + 当前预测192 + latent 平方1536，626,880 个固定读出参数，不重拟合、不增加历史输入 |
| 原生输入网格 | 完整同 record 的原 192 点 / hop96，首四个 native 窗回退原正仿射 head |
| 物理监督片段 | 512 点 / hop6，B8；片段不跨 record，optimizer batch 可跨 record |
| 训练通路 | 当前适配 encoder/head 生成 native 预测，固定 Ccap 可微输出，原 Hann 可微拼接，再切 512 物理目标 |
| 随机实现 | 每个 optimizer batch 内，相同 record/native 窗只前向一次，共享该次 dropout；不跨 optimizer step 缓存可训练预测 |
| dropout | 保留原 Transformer conv=.2、attention=.5，不改成 Sea-Wave personal=.65 |
| 损失 | .8 有效物理点 MSE + .2 每个有效物理片段的 negative Pearson，denominator 下界1e-5 |
| 边界 | 固定原 Hann-positive 支持，排除原本无预测的首点/尾部，不生成端点预测；非边界片段与 D27 512 混合公式相同 |
| optimizer / scheduler | AdamW，全部网络参数 lr=1e-5、wd=.01，无 clip/无 shuffle；原作者 cosine restart period10/t_mult1.2/minlr1e-7及 batch_step顺序 |
| 预算 | 各 fit 最多21轮、patience5；完整个人 pass 与尾 batch，严格更高 r 才更新 best |
| 选择 | 每个人仅自己的原 VAL 记录，原60秒块→个人宏 r；epoch −1 为真实原共享 FT+Ccap 起点，合法回退 |
| 评价 | 原全 record native192/hop96 → 原 Hann → 原 prediction-independent mask，同49人/752块；r主指标，MSE共同完整报告 |
| 对照 | 主比较个人 Transformer−已冻结 Sea-Wave personal；配对适配增益为个人 Transformer−原共享 Transformer；不新拟合其他臂 |

个人评价采用原全 VAL global64 的 batch 形状和位置，仅填该人的真实 native 输入，其余槽为零。网络没有跨 batch 的注意力或归一化；既有工程已验证该做法的原始波形差为零。正式每个 fit 在任何更新前都独立核对自身 epoch −1 的全部块 r/MSE 与既有共享强起点，绝对容差1e-4。失败保留并阻断该 fit，不伪造起点，不改容差。

## 精确几何与成本

以下是每个 seed、全49人各一 pass 的合计，B8 按每个人独立尾批计数。实际实现账本与协调端独立算术一致。

| 计数 | 每全人员 pass | 三 seed × 最多21轮 |
|---|---:|---:|
| 物理512片段 | 2,846,186 | 179,309,718 |
| optimizer 更新 | 355,800 | 22,415,400 |
| nominal 目标点呈现 | 1,457,247,232 | 91,806,575,616 |
| 实际有效目标点呈现 | 1,457,169,056 | 91,801,650,528 |
| Hann 未定义而排除的目标呈现 | 78,176 | 4,925,088 |
| 去重后 native192 输入窗呈现 | 2,744,146 | 172,881,198 |
| native192 输入样本时间呈现 | 526,876,032 | 33,193,190,016 |

`INPUTS.json` 中 `unique_record_sample_times=17,232,052` 表示这些原始 TRAIN 记录的可用共同长度总和，不是重复窗口监督量。512/hop6 片段并集覆盖17,231,446个目标时间点；有效支持并集与重复目标呈现分别按冻结清单计数。输入窗口、监督片段、目标点、optimizer step、唯一原始时间点均分开，不能混称样本量。

实际工程92155个 native窗、1449次forward、12次丢弃更新，23.62秒；三seed完整 VAL latent/head 波形差为0，原2256个块 r/MSE 最大差2.22e-16。独立合成两 record 检查覆盖 B8/B64 的首批、跨 record 批、尾批，完整原网格参考的输出/有效mask/解析参数梯度均通过，0真实信号或NN。没有重复执行完整 VAL 工程。

B8 physical512 两个计时步平均31.716ms，B64为32.226ms。此短测不承诺完整 ETA。全上限按单 worker 短测线性外推约197.5 worker小时，仅作成本量级；并发竞争、验证、保存和早停会改变实际时间。B64虽然少更新而更快，正式采用 B8 以保留 D27 的更新预算，不从 VAL 选择 batch。

## 资源、保存与失败

仅在2203 SATA新根执行；home已有资产只读。每 worker 4 个固定 CPU affinity、RSS16GiB、CUDA reserved8GiB。最多每卡4 worker、总8，先2→4→8逐级放行；每级已运行案例均达到100次真实正式更新并检查实际 GPU 进程/显存后再扩并发。资源观测来自这些正式案例，计入原147 fit，不重启、替换或另作训练 pilot。GPU有未登记活动进程则停止新增派发；每次准入至少空余8GiB，不发信号终止他人作业。

正式根上限10GiB，SATA至少保留64GiB。实际 PyTorch+Adam 初始化序列化 sizing 已通过。活跃 CURRENT 含当前 network、Adam、RNG、scheduler、游标与 best network；成功后 SELECTED 单独冻结，CURRENT 去除重复 best，保留最终 network+Adam/RNG。固定 Ccap/统计只存哈希引用。147案例、8个并发原子保存、每 checkpoint 512KiB metadata余量及全局256MiB报告余量的保守峰值为8,765,252,736 B，低于10GiB，余量1,972,165,504 B。保存不复制147份固定 Ccap buffer。

每2048次更新及轮末原子保存 CURRENT，保留完整状态材料；当前没有 resume 入口，也未验证故障恢复能力。遇失败保留 CURRENT、真实日志/进程/退出码与失败回执，不自动重试。每项训练由独立监护进程持有真实 Popen 子进程并保存 wait 返回值，即使队列退出也继续留痕。队列遇单项失败停止新增派发，排空已启动任务；不向训练 worker 发信号。

## 完成、验收与解释

全部147真实成功退出后自动汇总逐种子、逐人、逐块、全部轮次/选点、完整计数/成本和三张静态图，分别比较个人强对照与共享起点、Sea-Wave personal。选中权重的原始信号重放由独立 review 在结果形成后核验；训练/工程通过不等于数值复算或科研目标完成。

技术验收要求真实矩阵/起点/预算/保存/退出及数值复核；科学验收完整报告阳性、无增益或负向结果，不改变选点、窗口或新增“再试一个”。父任务一致性保持 public/train-val/已授权 SS07 边界，不开启患者、旧test、外部集、新数据或PR合并。

Transformer 的原生全时注意力、LayerNorm及拼接使有效物理点最多使用±190点范围，Sea-Wave为±124；Ccap、参数量、继承预训练及 dropout 也不同。两个方案均保留各自实际方法，本轮不能称纯架构、纯历史机制或完全相等计算量的消融。开发VAL已有多轮使用，个人选点仍无独立确认。

后续只保留一个有界待检验方向，不在本轮执行：若个人适配曲线显示共享起点有优势而较晚轮次恶化，可在同初始化/数据/更新预算下比较对共享权重的显式收缩，0控制加最多两个预先固定强度，约束个人漂移。它是基于个人适配证据的假说，既不保证提升，也不自动构成方法新意；是否需要该分支由完整D29结果及协调决定，不能按旧测试追分或扩展模型清单。
