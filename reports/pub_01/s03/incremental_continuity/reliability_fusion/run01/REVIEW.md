# D31 完整交付核查

## Technical：PASS

原冻结runner d2de2fc9/core3b4cb541/协议149c209b实际绑定一致，9fit全部5轮/23580更新，1830模型记录及T/W完整推理预算吻合，15输出规则11280块/735人/75story齐全。K/I/H使用同批次与原混合梯度定义，45个epoch状态保留，固定epoch4，无VAL早停/选点。专家eval/no_grad、不更新；VAL专家0新增前向。

首次prepare错误解释器缺NumPy在根建立前退出，原失败保留；既有env01纯合成通过，梯度最大差1.60391e−11。生产未重启、未重试、未改源；worker1615732/UID1012/ticks130563791，supervisor1615715/ticks130563777，真实Popen.wait EXIT0。跨聊天曾误报1615524已当时更正，不纳入正式凭据。

每epoch17167325有效监督点与全record I统计17216606、H统计17216301分开；raw尾64180和有效尾49281不混淆。batch末59保留。cache1706207388B与预定NPY字节精确一致，RSS/CUDA/root/wall均在上限内；统计/数据边界无扩展。

所有大数组/PT和可部署FINAL_GATE.json只留2203，镜像58项/8589455B的ZIP SHA `51713afcf164aa245e755c3ac45cf43e30350788d73a976d57f9ab144515aa21`及逐文件字节核对通过。本地只有路径/SHA、固定统计与标量结果；没有用generic JSON镜像带回学得gate参数。四张主图均已实际查看，坐标/图例可读，全部作中文解释。

## 独立复核：PASS

协调以独立 `pub_01_s03_ss07_reliability_audit.py`（SHA bd7bbb6b…）直接FIR过去卷积、不导入生产特征实现；核915条TRAIN缓存/原目标、9个TRAIN功率抽查、49条VAL EEG功率、I/H norm、45状态/Adam计数、9最终参数/个人TRAIN alpha以及全部11280块/735人/75story。最大绝对差7.72715e−14，小于事先1e−8门，0专家NN/新优化/选择，真实EXIT0。见[COMPLETED](coordinator_independent_v01/COMPLETED.json)和[EXIT](coordinator_independent_v01/EXIT.json)，由协调单独归档提交。

这是缓存之后的独立特征/状态/评分复算，不是新增独立专家NN。旧D29完整NN重放和D30旧分数同次复现作为继承证据，不重复计成本。

## Acceptance：PASS_WITH_LIMITATION；性能NO_GAIN

C r0.231533661优于K0.231444736/I0.231317857/H0.231420751，三seed方向一致，MSE亦同向较差。H虽比I好，但低于K/H0/H_PERSONAL；只有15/49人三seed平均r超过C，12/49人MSE较低。按预定门封存本具体方法，不再选人/seed/epoch/alpha。其阴性是有效科研交付，不代表整个持续目标完成。

训练轨迹为按窗数加权的batch有效点MSE/逐窗r目标，不冒充固定模型整epoch重评分；I较低的记录目标不证明泛化或收敛。alpha均值近0.5且未碰边界，但不能由此推定更宽边界会有益。拟合内专家TRAIN残差、重复seen-person VAL、样本权重/评分窗长差异是明确局限，尚未确定具体失败原因。

## Parent consistency：PASS；SS07 ACTIVE

同一公开EEG任务，无患者、下载、旧test/外部或其他节点；专家/旧结果只读。继承44841995更新加本轮23580是阶段账本，模型/样本/算力不同，不能称等量训练。双模型成本、H更长过去权限和原未来权限均披露，不能称在线因果。固定C保留，未启动下一fit；下一提案只供协调决定，普通gate不称ICML/NeurIPS新意。
