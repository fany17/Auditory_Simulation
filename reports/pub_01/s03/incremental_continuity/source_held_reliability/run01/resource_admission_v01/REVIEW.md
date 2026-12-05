# D33 准入调度调整：现有训练继续，暂不补新个人任务

2026-11-30 12:24:06 UTC，已实际启动独立准入守护。原 V03 科学源、协议、数据、batch、优化器、精度、固定步数和选择规则均未修改；goal 继续 ACTIVE。所有操作仅针对已登记的 UID/PID/startticks，不是模型恢复或重跑。

原因是实际 8 并发运行约 1,085 秒时，三个 W shared initial 仅完成 14,500–15,600 步；相对每项固定 1,209,439 步，当前吞吐线性外推 23.36–25.13 小时，超过原单 fit 12 小时上限。此为初期吞吐估计，包含共享算力和冷缓存，不能当作完成时间或已测提速。没有读取 CAL/VAL 分数作调整。

具体操作是只对原 supervisor PID1742077 / UID1012 / startticks131229983 发送 SIGSTOP，保留其原 Popen 对象。当前八个 worker 不接收暂停、终止、恢复或重启信号，继续原学习过程。当前五个 T personal 自然结束后暂不补新 T，让三个共享 W 获得更多可用算力；当本波八项自然结束，守护 SIGCONT 同一个原 parent，由它真实 Popen.wait 并继续原队列。不是减少总矩阵或以本波结果替代完整 297 专家与 18 门控。

[守护身份](ADMISSION_CONTROLLER_PROCESS.json)：outer PID1772912 / UID1012 / startticks131372450；[watch 身份](WATCH_PROCESS.json)：PID1772913 / UID1012 / startticks131372475。协调已直接核对两个守护存活、原 parent 状态 T 和八个 worker 状态 R；[首次快照](SNAPSHOT_00000.json)记录 W 19,200–20,500 步、T 15,400–15,800 步及约 13.5 GB 总 RSS。此时无正式失败，尚未测得腾出算力后的吞吐变化。parent 的 T 状态及暂不补位是有意行为，不能据此重启作业或自行 CONT。

[具体守护源](../../../../../../../scripts/pub_01_s03_ss07_source_held_admission.py) SHA `a8eb70c69827f57a3e3da2e37200347e5556f0fc1094b1bf8482ba541764611d`。PUB 实际通读并提出的两项修正已纳入：outer 和 watcher 均安装 SIGTERM/SIGINT 处理并在 finally 恢复同一 parent；同时核验逐 worker 32 GiB、全组 256 GiB、磁盘原限额和每张 GPU 至少 4 GiB 实际余量。缺失/复用 PID、worker 失败、外来 GPU 客户或资源异常均走恢复路径；不向 worker 发信号。

守护最长 10 小时，或距任一原 12 小时 fit 时限不足 120 秒时提前恢复原 parent 并留下失败/边界回执。没有延长或绕过原 12 小时上限。外层真实 Popen.wait 观察内层；内层异常/超时时外层再次保证同身份 parent 恢复。原进程身份必须重新核验，不能只凭状态文件判断存活。若守护异常结束而 parent 未恢复，协调应核对身份后恢复原 parent；不能恢复模型状态或重新启动训练。

元数据身份正/负控制已实际通过，0 真实信号、NN 或 optimizer；随后才进行了上述一次实际调度操作。[计划](PLAN.json)与[实际暂停回执](PAUSED.json)分别留存。定期快照只读进程和更新数，不读科学分数。最终同时披露单 fit 自身实际计算耗时与调度等待；由于延迟回收，原 parent 的 wait 墙钟时长可能包含已结束 worker 的等待，不能全部称为模型训练计算成本。没有产生新的科学性能结果。
