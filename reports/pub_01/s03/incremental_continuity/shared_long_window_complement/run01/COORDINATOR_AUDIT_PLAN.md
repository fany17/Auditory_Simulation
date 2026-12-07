# D48 结果前独立审计范围

源码scripts/pub_01_s03_ss07_shared_long_window_complement_audit.py，server ROOT/COORDINATOR_AUDIT_V01.py；实际SHA与完整输入pin见coordinator_audit_v01/FROZEN.json，冻结在生产STARTED之前，纯合成/旧metadata检查实际exit0。只复用原D44模型定义用于有界点检，不导入生产loader、deploy、评分、混合或聚合。

完整两支持E3+旧物理waves/valid独立评分15120块、224人、203目标组，28配对/448人/406组，6480旧桥和3共享权重/918资产/455输入/所有1365条推理计数。必须各支持独立块→人→宏，不能把多record当更多人。新缓存实际SHA/键/record/norm/模型身份与已真退出生产绑定。

仅预定EXTERNAL原rows[0]前5个完整1920窗、HELDOUT原rows[0]前8窗，各三seed独立批，共6调用39窗、2EEG。原norm/a,b一次物理变换；0原目标文件/训练/Mel/标定/TW前向。评分绝对1e−12、NN atol1e−5+rtol1e−5，finite先验；不按结果放宽。四CPU、RSS4GiB/GPU4GiB、600秒/64MiB审计根，真实Popen.wait EXIT；完成后才报告PASS。有限点检不冒充完整EEG→所有专家重放。
