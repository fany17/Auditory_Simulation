# D44 结果前的独立验收范围

本计划在六个正式fit与任何D44性能结果前制定。结果前再绑定实际协议/源码SHA，执行范围不随成绩改变；不是已经通过的审计。当前新正式fit=0。仅2203数值，Windows代码/轻量回执。

## 特征、统计与实现

静态核固定46音频、原426/49/752支持、时轴/zero-pad/Hann/Slaney/41tap定义和source身份，以及两网络与决定逐层一致。参数、公共初始化、梯度活动由已授权≤4实际TRAIN更新和必要纯合成验证；协调不重复工程训练。

特征独立核所有46个已存Mel的shape/dtype/finite及身份。固定按story词典序取首个TRAIN、首个VAL音频，各取输出帧0、中位、末帧，独立从原音频实现STFT/Slaney和中心化FIR公式核十带；原音频仅这两个source，非重新提取全46。特征比较预定绝对误差≤2e−6×max(1,abs(reference))，对应F64算式后FP32存储，不按真实差异改门。TRAIN统计独立从原目标及新Mel的已冻前缀重聚合，按实际record重复权重，共24,107,520点，验证VAL未参与。不得因本审计多读取旧test/外部。

## 完整终态、评分与尺度

全六fit必须60epoch/185160更新（总1110960），同协议/原输入/明确本attempt进程，所有真Popen.wait退出0，完整history、资源和失败记录。按60次已存VAL轨迹独立重建最早严格最大与ReduceLROnPlateau规则，核selected/final权重字节、Adam计数、最终状态及缓存绑定；不假称全部中间checkpoint重放。

selected/final全12模型fused包络缓存与原物理目标的9024块/588人全部独立重评分；selected的local/context分支描述也用保存缓存按同支持复算。六个selected的TRAIN正仿射由同次部署预测缓存和原TRAIN目标独立重求全局OLS及正斜率门，不新增NN或重新拟合神经网络。全原始/标定MSE、r不变、两组固定三seed波形集成、人/story反例和成本复算。分解人数/重复seed/三分支和模型数不得混为独立验证。

为使全TRAIN闭式尺度可独立复核，请将已必需那一次TRAIN部署的物理fused预测逐record保留FP64（6×24297126×8=1166262048B），不多做任何forward或另存目标/EEG。与已核845292960B selected/final VAL三包络、唯一Mel和checkpoint总量仍在原8GiB根保护内，实际精确文件header/原子临时空间写进正式预算。只保存当前必要一次，不每epoch额外存TRAIN。该缓存是审计证据，不新增科学规则。

主r/MSE独立centered-dot/corr公式，对finite正常结果采用abs2e−12+rtol2e−11；均值/方差与OLS充分统计重汇总容许浮点顺序，固定abs1e−9+rtol1e−10。非finite、未定义/校准无效不能静默忽略。范围包括失败本身的如实交付，不能以纯技术门通过替代性能或创新。

## 有限NN点检与资源

固定原VAL manifest首record的首1920窗，对每角色×seed的selected与final各一次，共12条窗前向（必要时沿原B8首批保持数值路径，最多12×8窗）；同一次取得三包络，不扩所有record/epoch。检查norm逆变换和缓存坐标。使用已静态审过的冻结模型实现时如实写“有限保存路径点检”，不冒称另一个独立模型公式或全EEG重放。NN预定容差abs1e−6+rtol1e−5，若失败保留事实并定位，不为通过静默放宽。

审计单进程4CPU/RSS8GiB/CUDA8GiB/1200秒、新审计子根64MiB（原证据缓存不复制）；0optimizer、0专家重训、0VAL再标定。一次全矩阵完成后执行，不在训练中查看分数或追加矩阵。实际完整范围/最大误差/未覆盖部分写明，阴性和局部失败照实保留。
