# D34 正式实现核验

2026-12-02，结论 **PASS_WITH_LIMITATIONS**。允许已提交 `e2410e1` 的 `input_v05` 按 [PROTOCOL_V02](PROTOCOL_V02.json) 唯一启动九项正式训练，不新增工程、VAL pilot 或候选矩阵。原 `input_v04/PROTOCOL_V01` 从未启动，作为历史保留。

协调实际审读四个运行源及最后集中修订，并在2203独立运行纯stdlib元数据核验。见 [机器回执](EXECUTION_REVIEW.json) 和 [独立脚本](../../../../../../scripts/pub_01_s03_ss07_hq_decaf_coordinator_check.py)。本次核验读科学数组0、NN0、optimizer更新0；不会把元数据检查称为模型数值重放。

- 实际协议SHA：`a765b234314ed542cfada690c5b162f3ce50ea9252d646e451bb73b64b6bafc6`。38份源/资产、四个运行源、原D29 INPUTS与VAL mask及执行决定均匹配；原426 TRAIN/49 VAL涉及521个既有EEG/包络路径的size/mtime完全一致，没有重hash大数组。
- 独立从记录长度复算DECAF 271064候选窗、4235更新/轮，正式上限272100更新、4011417600当前目标呈现点；选点/校准EEG 4403757窗/78891调用、forecaster含反转753312窗/13653调用，逐项等于协议。
- 原12次真实TRAIN工程更新、loss修正、几何/缓存检查、最后finite反例检查均核真实Popen.wait退出0。原模型/梯度与统计核验沿用对应已通过回执，不重复训练。
- DECAF常量预测/非恒定目标的平滑PCC梯度已修复并实际对作者实现验证；HQ平方根零处使用另行披露的有限梯度规则。五个NaN/Inf/缓存/校准反例确实被拒绝，真常量相关度仍为0。
- 最终源码保留HQ100检查点、DECAF部署选点及固定上限/早停、真实预测历史、同当前缓存的prior0与反转、TRAIN-only正仿射与原752块/2887631点支持。CURRENT/SELECTED与预测缓存复用，所有参数/数组仅服务器。
- 已审读退出竞态处理：poll未退出后遇/proc消失或VmRSS缺失先重poll，下一循环走同一Popen.wait；不会将该正常退出竞态当作另一fit失败。此项为源码路径核对，不冒称真实故障注入。
- 双卡各一worker、四核/RAM及GPU32GiB、根8GiB/SATA保留64GiB、每fit8h/队列48h；全部fresh-start-only，科学import前拒绝resume。实际启动身份与进度另存观察回执。

此审阅确认实现可进入已授权正式实验，不是性能验收。模型预算、选点次数与旧个人模型训练方式不同；lag0、离线窗口、dense warmup与尺度校准等适配均保留。重复内部开发数据不能提供独立SOTA或投稿充分证据，整体goal继续ACTIVE。

