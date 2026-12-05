# D45 实际源码与执行审阅

2026-12-04。已实际通读四个新入口及复用D44模型/规范/部署依赖，并独立核对2203实际源与本地字节、34个源/小资产、383个原输入stamp和11个已实hash继承资产的未变stamp。原协议SHA `606b72197c99d1b38b322948a5cc6dfd358d982ac154fc48de00f7bb2aaf4e0d`。

**本次唯一147fit实现可以启动。** 这是执行前判断，不是实际训练/性能PASS；新训练尚待唯一launch。无新架构或数据范围，原D44源不变。

- 每人仅原TRAIN+一条VAL，Grid按1920/hop960/B8构造，原49人305记录/17505窗/2221个人更新每全人员epoch，三seed最多139923更新；没有按全cohort尾批合并或跨record窗口。
- 模型全628131参数、原损失/规范/真尾部署沿原冻结实现，固定旧三TRAIN正仿射只作用fused，0新个人/VAL统计/标定、0Mel数组。−1按明确record-key复用D44原三头预测全块桥，错误缓存键必须拒绝，不增加整轮起点NN。
- 新AdamW3e-5及原plateau在baseline调用一次，完整个人epoch后验证/调度，最早严格最大含−1、pat5/21与实际最后epoch游标一致；每person/epoch随机流稳定且不依赖队列。eval不消耗训练dropout流。−1回退直接复制原selected字节，不称新的独立性能改善。
- 两best/两last bank交替，下一CURRENT原子提交前不覆盖其仍引用的bank；selected/last权重、缓存、record、epoch、更新、固定尺度SHA完整绑定。fresh-only、0静默恢复/重试。
- 完整空间保守forecast 6,413,993,376 B < 8 GiB，包含147个CURRENT、双模型、四bank及并发原子峰和标量余量；不依赖删除旧资产。2→4→8准入依当前身份/本人完整cache/真实首更新及资源，不依成绩。4CPU、4GiB RAM/CUDA每worker，6h/48h只是保护界；新个人实际峰/吞吐未测，正式首步观测不冒称已有实测。

必要CPU合成已真实Popen.EXIT0，worker3671877，外层1.751346秒，科学0.408348秒：人工跨record枚举、无替样/subject流、−1/tie/pat5、四种真尾长度、手算3839点三头raw和fixed误差0、错record-key拒绝及原子bank/字节复制。0真实数据、NN、optimizer或新标定。未重复D44真实工程。

协调独立audit源码 `e3987ba638287c7ec88a1055ef10dfacfd96779a1d1910c9192f202bff430c81` 已在结果前实际冻结，原计划全状态/保存评分与有限6 B8 NN范围不变；另四个纯算术/聚合/非finite合成实际通过，0真实数组。不是已执行147结果审计。回执见 `coordinator_audit_v01/FROZEN.json` 和 `SYNTHETIC.json`。

执行者提交原四源及轻量证据后直接唯一原launch，不再添加人类许可、真实工程或性能pilot；协调只核首次实际进程/缓存/更新，再等待完整矩阵真退出和冻结独立审计。原测试/外部仍关闭，不按途中VAL更改矩阵。交付仍需全seed/人/story、raw/fixed尺度、负例与真实/继承成本；普通微调、选点保障或技术PASS都不是SOTA/科研goal完成。
