# D29 正式运行接续

2026-11-19 10:30 北京时间，冻结147项个人 Transformer 强对照已实际运行，首八个 worker 均已更新，合计57400次更新；剩余139项尚未派发。队列 PID1536060 / UID1012 / startticks32731782。两卡各4项，采样显存4760/4774 MiB、利用率均100%，无队列或worker失败回执。完整身份、原始起点误差、实际更新和checkpoint体积见 [STARTUP_VERIFIED](runtime/STARTUP_VERIFIED.json)。此为启动快照，不是完整实验结果。

[正式方案](PLAN_V01.md)和[协议](PROTOCOL_V01.json)已在源码提交 `a8d5397` 冻结并推送，protocol SHA 为 `a3b8147de984afa4b01fd5f87e3ae8549ca882e9f344207d20dc382f5dc6c2c7`。[协调执行审核](FORMAL_EXECUTION_REVIEW.json)及协调启动观察由 `3326c91` 提交。正式训练从三seed已有完整共享FT+Ccap起点开始，不使用12次丢弃工程更新后的权重。Ccap共有626688个系数及192个bias，合计626880个固定数值。

2→4→8级准入的实际回执在 [runtime](runtime/)，既有worker的身份连续、训练未重启，资源观测更新计入原147 fit预算。每个fit先核对自身全部epoch−1块评分，再按固定B8/512-hop6、21轮上限/patience5、个人原VAL选点，严格保留共享起点回退。边界mask、时间权限与dropout差异见正式方案。

线程级资源核验发现，启动后每worker有11个线程已在指定四核，另3个NumPy预导入线程曾保留112核的允许范围。资源辅助在10:29:07核对登记PID/UID/startticks/实际argv及线程Tgid后，共纠正24个线程；10:30逐线程核验八worker的14个线程均在各自原slot四核。启动至该纠偏前不声称全线程严格四核，也未测量该区间逐核实际消耗。辅助PID1537729 / UID1012 / startticks32762554，持续只约束本轮后续登记训练线程，不触及队列、监护或其他任务。没有发信号、重启训练、改冻结神经源或重做数值实验。[辅助绑定](runtime/AFFINITY_ENFORCER_STARTED.json)及[首轮纠偏日志](runtime/AFFINITY_CHANGES_AT_START.jsonl)保留；辅助开销与模型成本分列。

CURRENT已实际保存约54.30MB，包含network/Adam/RNG/scheduler/游标及best材料。当前无resume入口，未验证自动恢复能力；失败保留真实日志、退出及状态，不自动重试。全部147成功后，冻结队列自动生成逐人/块/种子/选点/成本及三张图；选中权重独立原始信号复算与科学验收仍待完成。旧test/外部集、D27/D26/D28训练、患者及PR合并均未开启，SS07/持续目标仍ACTIVE。

## 首个完整训练pass

10:32北京时间已核验1024/sub-001的首个完整epoch，74305个物理512片段、9289次更新、38044160次nominal及38042649次有效目标呈现、71429个native192输入窗，均与冻结预算完全一致。验证选点遵守个人原VAL严格更高r及epoch−1回退规则，目前临时选中epoch0；不据单个人的中间选点推断整体收益。

同一原worker的CURRENT已继续至10240更新、epoch1，实际safe-load通过，166项Adam step均等于实际更新数，当前/best网络各3372617个参数，RNG/scheduler/游标齐备，冻结源未变。本次只读checkpoint/schema检查0新增神经前向、0重启，也不构成恢复执行验证。[首轮核验](runtime/FIRST_EPOCH_VERIFIED.json)及[实际epoch回执](runtime/1024_sub-001_EPOCH_000.json)已保存。完整147项及后续独立重放、科学验收仍待，训练按原冻结矩阵持续执行。
