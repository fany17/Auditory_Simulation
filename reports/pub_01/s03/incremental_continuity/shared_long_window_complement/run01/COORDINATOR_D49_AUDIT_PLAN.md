# D49 结果前独立验收范围

2026-12-04。配合[唯一执行决定](COORDINATOR_NEXT_DECISION.md)。当前只固定覆盖范围，实际审计脚本/新协议/输出schema到齐后绑定SHA，必须在正式教师/学生运行前冻结，不读取中途性能后扩大点检。本计划不增加正式训练或教师预算。

## 运行与来源

核唯一协议、实际代码、源权重/统计/缓存输入、TRAIN/VAL allowlist、所有旧reference桥、teacher阶段与六fit的真实PID/UID/startticks/Popen.wait，固定更新/窗口/辅助有效呈现/VAL/最终校准、真实worker和queue时间、独立审计成本。原teacher/学生初始化、原随机流/排列、选点与尺度规则分别核；原D44控制只能在冻结同源条件下复用。

## 教师及固定参考

独立按426元数据和原phase offset核T与学生/E异序record join、合法Hann支持及mask全部24275628点，窗口辅助47396664/轮和全6fit17062799040呈现。teacher q完整FP64数组/所有原SHA/未变stamp、全点有限、非法点占位0且不能进入损失。不能把这些全量身份/mask检查说成全量教师NN重放。

原49VAL固定T3/W3/E3/C6/ETW9全部使用原可信缓存，独立重建与评分，不导入生产的混合/评分/聚合函数。全7520既有桥（T/W/E各3seed×752和旧E3×752）核实际参考身份；参考记录与mask不能因错误而择子集。

teacher q的新NN点检只预定两个TRAIN片段：原学生TRAIN列表第一条的首CORE，及最后一条的末CORE；各三W seed，共6次W调用。按原完整记录normalize后同shape/stride切片直接跑冻结W定义；T分量从原Z/P/Ccap作独立FP64/Hann重建，E分量从已存TRAIN fused加原affine，三类等权后在同mask坐标对q。约束W调用数/输入点和实际recordID在最终FROZEN中以metadata展开，禁止结果后换片段。0T/E教师NN，0teacher重拟。教师两片段以atol1e−5+rtol1e−5预定浮点门，缓存/评分参考abs1e−12；不按失败改门。全部q的模型数值正确性不由有限片段单独证明，报告必须保留此覆盖限制。

## 六学生完整保存结果

独立核每项60轮/185160更新、总1110960、360条VAL历史和原最早严格r最大选点、selected/last绑定网络与cache。逐块→逐人→49人宏；全selected/last三head原物理r/MSE、六selected标定fused、G3/D3以及所有固定配对/故事表重新聚合。原在线TRAIN损失摘要不冒称重新计算全部训练梯度或每轮权重。

六selected一次既有TRAIN预测cache，按原426记录/commonN和原y独立流式重算全局正仿射与保存充分统计，0新增TRAIN NN。比对raw/校准MSE与positive affine下r不变，校准失败必须保留，不能静默换拟合来源。

学生原EEG点检只每个G/D×seed的selected，在原VAL列表第一条的首个原B8瓦片，共6调用/48窗。使用冻结原模型定义及独立normalize/inverse scale与tile坐标，不导入生产deploy/评分器。比较保存的三头raw物理输出，atol1e−5+rtol1e−5；0last/其他人/其他支持/额外teacher推理。若selected cache或源不合法，直接失败留证，不增加点检“找一个能过”的样本。

## 合成与输出边界

在真实运行前用小纯合成核独立mean/Pearson/MSE、mask与非finite拒绝、不齐记录的人员宏、正仿射OLS、等权三个三seed族、teacher和学生预定tile几何；复用已验证旧算子，不重做模型工程。检查全部生产表schema后一次固定完整数值审计源和预期输出计数。

科学数组、checkpoint、q、系数仅2203；本地仅源码/轻量回执/表图。审计资源初定4CPU/RSS8GiB/单GPU4GiB、1800秒/独立轻量根≤32MiB，输入只读；以实际纯合成/源/geometry检查为准，不在Windows解码数值。独立结果需区分全保存评分/全OLS/mask/身份和有限EEG点检；普通集成与蒸馏、已暴露VAL不因technical PASS变成SOTA或创新。goal ACTIVE。
