# D45：唯一个人长窗口 envelope-only 对照

2026-12-04，PUB-01-S03_SS07内已授权实现。依据D44/run01/COORDINATOR_NEXT_DECISION，原49人305TRAIN、3seed共147fresh fit，D44共享L_E SELECTED初始化，冻结旧EEG/target norm与各seed原正仿射。无Mel数组/音频/新特征，无真实工程更新或VAL pilot，旧test/外部/患者关闭，所有计算与载荷仅2203。

原30秒1920/hop960/B8，每人完整无放回排序SeedSequence([seed,45,actualSubject,epoch])，dropout稳定派生流；AdamW3e-5/WD.01，PCC三头原目标，clip5/FP32/TF32off。plateau先用−1基线初始化，最多21轮/pat5，最早严格个人r选择包含−1，精确tie保更早。−1从D44同record键缓存与原目标全桥，0新增共享NN；选回−1时复制原SELECTED容器字节，不以torch序列化差异伪造模型变化。

每人仅自己TRAIN+VAL GPU缓存；选择raw fused r，固定原a,b仅fused MSE，raw local/context同模型描述，不是短窗控制。保存完整初始/selected/last三头物理FP64、CURRENT/Adam/scheduler/RNG/真实终态游标和2best/2last原子bank。新CURRENT提交前旧引用bank保持可读；fresh-only，不支持自动恢复或重试。最终只有PERSONAL_E3等权三seed固定尺度波形，0新NN/标定或权重搜索。

完整上限139923更新/1102815窗/2117404800输入与目标呈现，每全49人轮17505窗/2221更新；VAL上限98280窗/13356calls/188697600输入点，−1不计NN。保守CURRENT24MiB/model4MiB上界、四bank及并发临时/标量余量全部纳入新根8GiB；prepare将实际核总forecast和SATA至少64GiB余量。2→4→8准入只看自身PID/UID/ticks、完整own-cache、至少首个真实B8优化和资源，不读中途性能。

代码范围为personal_long_window driver/core/train/synthetic四入口，明确引用冻结D44 joint/model/data。首prepare对3初始/3selected cache/3a,b/2norm实际SHA一次，之后未变stamp复用；原EEG/目标仅已有stamp，不重hash大信号。纯合成只用人工坐标/标量/临时I/O，无真实NN/optimizer或原信号；实际源/协议及真pure回执一次协调核对后立即唯一launch。

历史准备时尚无D45正式训练/新性能，后续已完成原矩阵，见末节。−1保护带来选点保障不等于独立泛化；需全seed对原个人T/W、单系统PERSONAL_E3对强C6，保留人员/story与raw/固定尺度反例，普通个人FT不称创新/SOTA。goal ACTIVE。

## 历史原队列实际运行

2026-12-04 03:15:56（北京时间）一次自身核验：原监督3672841/UID1012/ticks159759410真实S，target8已按2→4→8原资源规则自然准入，快照1项完成/8active/138pending。8自身PREIMPORT/STARTED及实际/proc身份/四核/GPU相符，每人完整own-cache，实际更新20–670，各原始与固定尺度三头−1块桥差均0，无FAILURE/EXIT；未读取中途成绩。PROCESS、ADMISSION_4/8与LAUNCH_OBSERVATION_V01为实际单次启动证据。原147矩阵继续，不重启或扩模型，完成全矩阵及真退出后再做既定标量图文/协调预冻审计。

## 当前终态：D45原147矩阵完成

2026-12-04。原147项全truePopen.EXIT0及parent/finalizer/root成功退出齐；实际1735完整人epoch/80729更新/636433窗、11个−1、0新工程/规范/标定/旧test。selected均r.210044737325、PERSONAL_E3 r.229735393058/MSE.243752913406，均尚未达到原个人T/W整体及强C6主性能门。独立预冻371037检查、全27824保存块行与限定6B8/48窗NN点检真实PASS，评分max1.77636e−15/NN0，非全EEG或全部epoch重放。完整14表/五图/中文正文正在实际终验和绑定归档，goal ACTIVE，不追加该矩阵或新NN。
