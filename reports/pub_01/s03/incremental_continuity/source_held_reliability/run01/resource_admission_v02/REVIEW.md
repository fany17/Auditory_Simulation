# D33 V02 运行时限修订与真实交接

2026-11-30 13:02:15 UTC：V02 已实际接管准入监督，三个原 W_INITIAL 训练未中断。此为运行资源修订与进程核验，不是科学结果或最终模型审计。goal 继续 ACTIVE。

## 修订范围与依据

在第一波五个 T 任务自然完成后，对452.6秒实际窗口测得 W 每秒更新约28.72、46.84、28.94次。按每项固定1,209,439次更新外推，总运行约11.94、7.56、11.85小时，两个任务贴近原12小时上限；旧守护最多暂停准入10小时，届时重新增加竞争会进一步影响运行。估计不是完成保证，没有读取CAL/VAL成绩作为依据。

[显式修订](COORDINATOR_RUNTIME_LIMIT_AMENDMENT_V01.json)仅将当前三项 W_INITIAL 的墙钟上限从12小时改为24小时。其余fit仍12小时，7天总队列、CPU/GPU/内存/磁盘界保留；297专家、18门控、16,948,959次正式更新、固定epoch及选择规则不变。交接后独立重核16项冻结科学源/配置SHA全部相同，协议仍为V03 `504c963102480c46e73369b08b62810ac9cf71b8f31b3e95d427d5f684a804c2`。

## 真实交接与进程

仅向V01 watch PID1772913发送一次SIGTERM，未向任何训练worker发信号。[V01真实退出](coordinator_admission_v01/CONTROLLER_EXIT.json)记录outer的Popen.wait=1：这是主动退役守护的预期退出，不是模型失败。两个旧守护实际消失，原parent自然收取第一波5项T的成功退出并按原队列准入下一5项T；没有重复拟合。

[V02身份](ADMISSION_CONTROLLER_PROCESS_V02.json)：outer PID1805262 / UID1012 / startticks131595029；watch PID1805264 / UID1012 / startticks131595045。原supervisor PID1742077 / UID1012 / startticks131229983 已重新处于有意SIGSTOP的T状态。[交接后直接核验](ADMISSION_V02_HANDOFF.json)确认两个守护存活、无正式失败、八项worker仍在运行；三个原W的PID分别1742130、1742131、1742135，真实更新81,000、107,300、80,900，均大于修订前快照。下一波T为sub-008/009/010/011/012，已有800–900次更新。本段为带时间戳快照，不替代今后对真实进程的核对。

## 原12小时逻辑的处理及边界

原科学parent内存中的12小时检查没有被修改。V02暂停其新准入，当前worker继续训练；当本波全部自然完成，恢复同一个parent，由其原Popen对象真实wait并继续队列。不能把外层24小时守护误说成改写了原parent时限。

PUB已逐段只读审核实际V02源，纯元数据检查通过4项身份拒绝和10项恢复策略案例，0真实信号/NN/优化更新。watch和outer的finally均使用同一持续监督逻辑：健康W仍活跃时，普通异常或TERM不会盲目CONT；已确定的原始startticks时限、真实资源边界或worker失败先行判断，不被后续nvidia读取错误吞掉；临时驱动读取错误继续监督。日志写盘OSError不阻断已确定的恢复动作。兜底时钟锚定原W startticks+24小时−120秒，而非新守护启动时间。人工或其他外部CONT优先，不会被重新STOP。

实际监督仍有操作限制：不要对原parent自行CONT；若同时失去两层守护，需要协调基于原PID/UID/startticks和各worker实际状态处理，不能凭单个JSON判断活性。T恢复仍被科学入口禁止，不能因监督异常自动重启T。

[V02源](../../../../../../../scripts/pub_01_s03_ss07_source_held_admission_v02.py) SHA `42015e7e4660f7e087bb1bb151c6c6ed5d9eb885ab3d242849f93a4df0421cfc`。11份轻量JSON的镜像经[逐项清单](MANIFEST.json)核SHA/字节；[原ZIP](ADMISSION_V02_LIGHT.zip) SHA `5d1fbd91d5f8d8c84ffe415b39ac4ac25cbdff058ed31924c37cf2d13e8decfa`。不含数组、权重或可部署参数。
