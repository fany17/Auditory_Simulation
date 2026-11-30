# D32：既有TRAIN缓存的目标与权重诊断

归属PUB-01-S03_SS07，患者FORBIDDEN，目标ACTIVE。按[D31后的协调决定](../../reliability_fusion/run01/COORDINATOR_NEXT_DECISION.md)做只读诊断；不优化、不新建候选、不读取VAL数组或原EEG，不调用专家。D31原始数据、模型和旧结果只读。

## 固定状态、口径和几何

3seed×K/I/H×零初始化/既定epoch4=18固定状态。初始预测相同但梯度参数化不同，全部分别保留。仅原49人/305个人TRAIN缓存、原I/H TRAIN统计、原最终小参数，按原顺序流式处理每record，不重拟合统计。

五种固定参数诊断（90个全矩阵目标行）：原512/B64每batch等权、原batch按窗数加权、人内512窗平均再49人平均、人内3840块平均的clamp相关、人内3840定义域物理相关。人员方法MSE先在每窗有效点平均，再人内窗平均；不是人内全点平均。前两种分别是原每步等权与原轨迹汇总的静态版本，均非重放沿Adam变化的轨迹。

| 口径 | 完整窗/块 | 名义点 | 原Hann有效点 | 几何NA | 截尾原点 |
|---|---:|---:|---:|---:|---:|
| 512/hop512 | 33531 | 17167872 | 17167325 | 0 | 64180 |
| 3840/hop3840 | 4334 | 16642560 | 16642246 | 0 | 589492 |

完整record-local块从0开始，只截尾、不跨record；[BLOCK_GEOMETRY](BLOCK_GEOMETRY.csv)列全部37865块与有效点。每人4–8条记录，冻结窗数比例不是实际MSE系数，原512每人的batch点MSE与逐窗r系数分别计算，不从窗数范围推定失败原因。

## 数值定义与保存边界

解析求MSE、1−r的完整参数梯度及.8/.2加权梯度，原r使用中心化平方和乘积开方后clamp1e−5；另列3840无clamp物理Pearson。分母处于clamp区间时分母梯度0、保留分子梯度；常量目标在精确中心方差0分支下r和相关梯度均0，物理r为NA。少于2有效点块统一几何NA；物理方差退化独立列明，保留clamp与MSE，不把不同状态剔除后的定义域当统一支持。输出全部18状态交集及每状态差异。

逐状态给raw/加权范数、夹角、合成方向余弦和WD=.01theta项；零梯度夹角NA。K的有符号dMSE/db、d(1−r)/db及加权合成导数保留，解释方向时不将静态梯度当Adam实际更新或泛化因果。完整梯度及WD向量只存2203的SERVER_GRADIENTS/PERSON文件，因为WD可反推学得参数；本地只标量范数、符号导数、余弦、路径/SHA，无学得参数或原数组。

## 实际源、预算与合成核验

[协议](PROTOCOL_V01.json) SHA `0d197798f17fd79349daab693d7b4eb3168b2034a94db7a7d20f300a4d9ed426`。服务器pub_01根下：driver `s03_reliability_gradient_diagnostic_20261130.py` SHA `cce8ba3c38db6650bebf522043afa7903361cf17be68d670c3170217856cc109`；core `s03_reliability_gradient_core_20261130.py` SHA `c362746e859e743e03dcccc631f481cdd33386ff9fbf8b39f53fb38504018559`。新输出根为driver同名目录，本地[driver](../../../../../../scripts/pub_01_s03_ss07_reliability_gradient.py)/[core](../../../../../../scripts/pub_01_s03_ss07_reliability_gradient_core.py)。

4核CPU在数值库导入前绑定、CUDA不可见，RSS≤4GiB、wall300秒、新根≤128MiB、SATA保留64GiB、新缓存0。输入cache/hash、TRAIN统计和最终参数hash均绑定；仅解码既有915 TRAIN缓存。预计681570个状态窗计算，90目标行、2646个人行。真实进程/退出和成本落盘，不自动重试。

[原合成](SYNTHETIC_V01.json) AD最大差5.55e−17/FD6.31e−10，覆盖mask不齐、clamp激活、尾批1、零/非零1与5参数，门限1e−10/1e−7。V01冻结与协调追加人员口径验证交错，因此不重写原源/协议，而以[独立补充](SYNTHETIC_PERSON_V02.json)验证49人1/2/3不等窗数手算、512/3840、clamp/物理和完整人员NA；手算最大4.44e−16、AD6.16e−17、FD2.79e−10，原门未变。

补充v01用0.3常量，浮点均值未保证与输入逐位相同，未确实触发已冻结“中心方差精确0”的分支，因此预期NA断言失败；[首次失败](SYNTHETIC_PERSON_V01_FAILED.json)和原代码保留。v02仅将合成常量改精确0，不改正式源、实际数据或容差。全准备0真实数组解码/专家NN/optimizer。

正式执行以补充PASS及实际冻结为前提，按已获授权直接唯一supervise，不额外等待用户许可。结果仅能定位同TRAIN上的权重/梯度差异；任何新方法或系数须依据完整结果另冻，不从VAL求导或搜索alpha。
