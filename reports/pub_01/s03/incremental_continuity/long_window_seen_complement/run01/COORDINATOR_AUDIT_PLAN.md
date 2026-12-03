# D47 结果前独立审计范围

依据D46的唯一D47决定，源码草稿为 `scripts/pub_01_s03_ss07_long_window_seen_complement_audit.py`。实际V02生产源/协议已核，审计source7b5ccab9…/FROZEN e408e0aa…已在首次D47新分数前冻结，pure/metadata实际退出0；科学审计尚未执行。

独立来源从原D40 PROTOCOL/manifest/旧三控制表与D45规范、尺度、144个fit完成回执取得，不导入生产loader、预测/融合/评分函数。仅有限NN点检可复用原D44已核模型定义，不声称架构独立实现或全量EEG重放。

全原48人/596块/2,288,592点、七公式4172块/336人/35story、十四配对672人/70story逐键核对，另1788原T3/W3/C6桥与原positive mask/七列物理坐标确认。E3按原D40顺序p000…p047，不根据人/seed表现调整。独立直接九成员系数与块r/MSE、人宏及故事宏；保存分数固定绝对门1e-12，非finite拒绝。固定scale只能在E单seed逆TRAIN统计后应用一次。

NN只原D40第一人sub-002的首15360点：三seed各一个B8/8个1920点输入，共3次调用24窗，合成E3与保存首段比较，原NN门atol1e-5+rtol1e-5；无尾或额外层pilot、无训练/尺度拟合。审计只读一条EEG，不读任何独立目标文件、音频/Mel、TRAIN/CAL/VAL、其他21seen/heldout/外部。

身份核原144 selected与已核实际SHA/stamp、两个norm/三个原affine、记录与缓存manifest、全部来源源码/协议及真实父子退出/预算；生产准入已实际hash的重资产不反复重hash。不重复D30/D40/D45上游审计。仅新E3保存cache核一次实际SHA。

一worker四CPU、RSS4GiB/CUDA4GiB、600秒、64MiB审计根；正式完成且真实EXIT0后执行一次。保存真实Popen.wait、checks/maxerrors、有限NN实际数和全部表SHA，Windows仅代码/轻量回执。任何失败保留证据，不偷偷放宽容差或重复NN。
