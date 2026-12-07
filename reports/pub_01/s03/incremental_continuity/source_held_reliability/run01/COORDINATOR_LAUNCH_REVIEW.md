# D33 V03 已正式启动

2026-11-30 12:00:50 UTC，协调直接核对 2203 进程和实际更新，确认完整队列已运行。[机器启动回执](COORDINATOR_LAUNCH_OBSERVATION.json)记录 supervisor PID1742077 / UID1012 / startticks131229983，8 个 worker 的 PID、UID、startticks 及互不重叠的 4 CPU 绑定全部吻合；3 个 W shared initial 和 5 个 T personal 均已有实际更新，合计快照 1,900 次，两张 L40 利用率均 99%，当时无正式失败或退出。该数是启动快照，不是当前进度或完整结果。

正式代码提交 `8c2c327`。原服务器 `input_v03` 四入口及全部 16 个冻结依赖已逐 SHA 核验；[协议](PROTOCOL_V03.json) SHA `504c963102480c46e73369b08b62810ac9cf71b8f31b3e95d427d5f684a804c2`，[工程汇总](ENGINEERING_V03.json) SHA `d1746fa40df2b11db05483f57c95a767423dda966c651322398bfe2b7cc6eb2b`。独立 [EXECUTION_REVIEW](EXECUTION_REVIEW.json) 已写入服务器并由唯一原 launch 读取。

实际审阅核对 147 项 T 个人训练的逐人几何、CAL/VAL 预测和门控有效点，全部与独立整数枚举一致；V02→V03 科学字段不变，仅资产绑定和恢复边界改变。正式矩阵为 297 专家 + 18 门控拟合、16,948,959 更新、90 条预定评分规则。此前 13 次工程更新单列，不转为正式权重。

[T 恢复限制](COORDINATOR_RECOVERY_REVIEW.md)继续生效：两次原准则失败保留，T 不允许恢复或自动重跑；保存 CURRENT 不等于验证了恢复轨迹。W 已通过的恢复机制保留。并发目录扫描修正、T 拒绝检查及三 seed fold 统计一致检查均在 V03 以 0 新 NN/optimizer 完成。任一真实运行失败应按身份和保存证据处理，不因观察超时或无聊天更新而重启。

当前尚无 D33 完整性能结果。D30 固定 C 的开发 r=0.231533661 仍为强参考；是否改善只能由既定完整结果判断，不能据成功启动、预算增加或 helper 上升宣称超过原强部署或 SOTA。goal 保持 ACTIVE，旧测试/外部数据和未经授权范围继续关闭。
