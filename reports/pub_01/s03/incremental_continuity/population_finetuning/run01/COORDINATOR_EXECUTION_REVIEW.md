# D43 完整群体微调执行审阅

2026-12-03。**PASS_WITH_LIMITATIONS，批准唯一三种子正式队列。**实际执行回执为 [EXECUTION_REVIEW.json](EXECUTION_REVIEW.json)，绑定 `input_v04 / PROTOCOL_V02.json`，SHA `7e82aff665e70ab5c83f7ee450652235e76079fea5b08f9fc1290132acbe0ccb`。已实际读完三入口及最终 driver 差异，并在2203逐项核对41项源/小资产、525项原输入stamp；没有读取中途性能或增加真实工程。

## 科学实现

原三个共享initial、426 TRAIN/49 VAL、原TRAIN通道统计和752块支持保持。沿D27作者Small、record局部512/hop6/B8、原顺序/尾批1、0.8 MSE+0.2负Pearson与原AdamW/cosine restart/动态WD；全部475记录一次缓存，不物化全窗。协调独立几何与执行者一致：每轮501680更新、4013433窗；三种子30轮硬上限45151200更新，最多93次VAL/69936前向。

每fit先做必需−1完整VAL，固定逐块r/MSE绝对1e−6起点门，保持原D27 GPU精度。此门不是独立FP64评分算术的2e−12门，不混称。之后每完整轮按49人宏r严格增加选点，patience5，保留−1/best/last，不能用MSE或个别被试择点。选点保护下的VAL非负增益不等于无偏泛化。

## 实际检查及保存恢复

必要纯合成V02真Popen.wait EXIT0（worker3569839/UID1012/startticks153820248）。完整501681项调度表、两轮1003360次batch_step、6个边界恢复下一调度、原子状态/RNG及真实Windows原语的模拟跨记录/尾批均通过。科学段5.109秒/外层6.661秒；真实EEG、NN和optimizer更新全为0。此前语法失败和测试构造次序失败均保留，未改数学或放宽门。

最后仅修运行保护：第三fit准入读取当前worker自身progress和STARTED身份，并要求该attempt新增至少100更新；恢复跳过已完成项及最终汇总必须核同进程真实EXIT0。8个纯metadata正反例实际通过。训练与纯合成数学源逐字节不变，复用已成功pure，不再重复工程。

CURRENT按2048步和轮末原子保存全网络、Adam、scheduler、RNG、游标、轨迹、best/stale与访问/成本。两last+两best缓存轮换，下一原子CURRENT前保留当前引用bank；最终仅manifest指向实际选中/末轮bank，不追加推理。恢复只同协议原CURRENT、旧进程确已退出且显式决定，无自动重试；未持久化尾段成本保留未知/范围。原数据、历史失败与旧结果不覆盖。

每worker4CPU、CUDA12GiB/RSS8GiB；2→3并发仅资源准入。fit240h/queue504h是保护界，历史193.990 worker-h仅投影；根512MiB含临时副本，SATA至少64GiB空闲。

## 结果前固定独立验收

[独立源及预算已冻结](coordinator_audit_v01/FROZEN.json)，源SHA `68a8538fb29ebeb7d343a1a74755aaddeecef6987a3422930c3b81e032d5b882`。只在完整三fit和实际退出后运行：独立核保存状态、全部epoch严格选点/早停/更新计数/调用成本；选中与末轮共4512块/294人行全部对原VAL目标重评分，另核2256个已存−1块。固定首VAL记录首4096输出，至多6个不同权重各一次4220输入点的原作者逐层前向；同SHA可去重。不是全EEG重放、全部中间权重复算或训练轨迹证明。0拟合/校准，4CPU、RSS/CUDA各4GiB、300秒。

这是补全原基线群体适配的证据，公开仓库缺少完整population入口，不能称逐项论文复现；旧test与外部数据继续关闭。当前审核通过不代表训练已完成、性能改善或SOTA，goal仍ACTIVE。
