# D31：冻结专家的TRAIN可靠性融合

归属PUB-01-S03_SS07，患者FORBIDDEN，持续目标ACTIVE。沿用[D30之后的协调决定](../../fixed_fusion_diagnostic/run01/COORDINATOR_NEXT_DECISION.md)，不重训专家、不增加数据或包络预测支路，不开旧test/外部。所有计算/信号/权重及数组缓存仅2203。

## 唯一矩阵及目标

每seed1024/2026/31415，使用原49人的个人T/W选中权重，拟合共享K/I/H各1项，共9fit。输出 `W+alpha*(T−W)`；`alpha=.25+.5sigmoid(b+w*f)`，K仅b，I/H含b及4个w，全部参数float64并初始化0，起点等于固定0.5。固定C/TT/WW原结果保持完整强对照。

四个目标不可见基础量为T²、W²、(T−W)²、原TRAIN标准化EEG64通道均方功率。I对当点基础量取log(q+1e−8)，H先对严格过去96点原共同Hann有效观测求均值，再取log。未知端点不作为0观测；真实record边界重置，512训练窗/批边界不重置历史。I/H每seed各自只用原305个人TRAIN记录的有效特征拟合float64均值/标准差；std≤1e−12标为常量、std置1且标准化特征置0。H无有效历史处使用TRAIN均值，即标准化后0。

固定512/hop512/B64，原记录顺序和递增窗序不打乱，保留尾批59；每fit5epoch/2620更新，固定epoch4为唯一输出，不评估VAL早停或新选点。Adam lr=.001/wd=.01，其余PyTorch默认。实际冻结混合目标保持D29梯度：batch全部有效点的MSE×.8 + 逐窗平均(1−r)×.2，r的范数分母clamp1e−5；+.2是相对D29目标的固定常数，不改梯度。三臂采用同实现。不是按有效点数不同的窗均匀平均MSE；已按协调审核纠正初稿。

H增加两项0拟合干预：H0将全部标准化特征置0，仅保留训练bias；H_PERSONAL使用该人原TRAIN全部有效点的平均H alpha，冻结后用于VAL。后者包含H缺失历史点的TRAIN均值填充输出，不使用VAL平均alpha。干预不能用于挑选主模型。主要比较H对C/K/I，完整三seed、人/story/块和r/MSE均交付。

## 精确几何与成本边界

| 每seed/epoch口径 | 实际冻结数 |
|---|---:|
| 个人TRAIN记录/原样本点 | 305 / 17232052 |
| 完整512窗/批数/尾批 | 33531 / 524 / 59 |
| 监督名义点/监督Hann有效点 | 17167872 / 17167325 |
| 全record有效I统计点/真实过去H统计点 | 17216606 / 17216301 |
| H无有效历史但当前有效点 | 305 |
| 原record未进入完整512窗的尾点 | 64180 |
| 其中Hann有效而未监督尾点 | 49281 |

后两项不同：64180含14899个原Hann未定义尾点，不把缓存有效点与监督有效点混为一个计数。9fit共23580更新，名义772554240/有效772529625个监督点呈现，均为原数据重复，不是新独立样本。

仅一次新增TRAIN专家预测，915个T模型记录+915个W模型记录。T显式采用原TRAIN全phase总252454 native窗决定global64槽位：595122实际输入窗、537123保留、9300调用；W原core4096/halo124：13146调用、54725511输入样本时间。T自身明确eval并断言全部module.training=False，同时no_grad；冻结指不更新专家参数，不改原Parameter包装或原生派发。

VAL直接复用D30已核验缓存，无新增专家NN。49条VAL EEG各仅读一次，得到原TRAIN标准化后的功率并在RAM复用于三个seed；不拟合VAL统计或校准。最终K/I/H/H0/H_PERSONAL共15规则，11280原块、735人行、75story行。

## 输入、资源及实际源码

[PROTOCOL_V01](PROTOCOL_V01.json) SHA `149c209b5ce6a799730744cbf173e670bc1c95b18a268fcb4cb6e7ccabe644d1`。

源：[driver](../../../../../../scripts/pub_01_s03_ss07_reliability_fusion.py) SHA `d2de2fc9018d9d6b91b6a7eafbc5d6c64595852f945d23ba6d2afa217f184db5`；[numeric core](../../../../../../scripts/pub_01_s03_ss07_reliability_core.py) SHA `3b4cb5418eb5c1a59b83d82c2a54ec102b2434cf22b0aca2f50617f7f896d493`。服务器源分别为pub_01根下 `s03_reliability_fusion_20261130.py`、`s03_reliability_core_20261130.py`，新输出根为同名fusion目录。

缓存仅 `[N,4] float64[T,W,target,EEGpower]`及bool原mask，共1830个NPY，精确预计1706207388B，另预留16MiB元数据，上界1722984604B。I/H特征逐record从权威缓存在RAM派生，不落盘；新增VAL功率及特征在RAM，VAL专家缓存仍在D30，不重复写入新根。最终权重、checkpoint、数组不回传Windows。

新根≤4GiB、cache≤3GiB、RSS≤16GiB、CUDA reserved≤8GiB、SATA保留64GiB、wall≤1800秒；一张空闲L40、4核在科学Python导入前绑定。supervise核实际FROZEN/协议/两个源SHA及指定GPU无compute client，真实Popen.wait退出留痕，不自动重试/恢复。

## 准备检查及当前状态

[SYNTHETIC_V01](SYNTHETIC_V01.json)通过，中央差分与autograd最大差1.60391e−11（原1e−7门），另比对原D29 mixed_loss+.2、严格过去/原端点排除/record重置/缺失归均值/log顺序及零初始化等权。0真实信号、0权重张量、0专家NN、0optimizer。prepare先误用了缺NumPy的stdlib解释器，源及算法未变，root尚未建立；[原失败记录](PREPARE_INTERPRETER_V00_FAILED.json)保留，再由原env01解释器完成。

截至本PLAN写入，D31仅准备/冻结，正式新推理与优化均未启动，待协调对上述实际源和协议一次核对。专家TRAIN预测是拟合内输出、非OOF；旧VAL反复开发，H额外过去权限最远约t−286，系统仍继承专家未来权限，不能称在线因果解码。普通gate与历史命名不代表创新，已知DECAF等相关工作不能略过。最终技术、性能和父任务验收分开，阴性照实封存。
