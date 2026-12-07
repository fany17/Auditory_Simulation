# D45 结果前独立验收范围

2026-12-04；依据[D45唯一科学决定](../../long_window_joint_acoustics/run01/COORDINATOR_NEXT_DECISION.md)。本计划先于D45新拟合和成绩；待正式实现确定实际文件接口后绑定独立执行源/协议SHA，不以未知接口伪造已运行审计。协调负责一次独立数值验收，执行者不重复该验收；纯标量报告不算独立数值复算。

## 保存状态和数据支持

全147项按seed/subject唯一键核验原三共享SELECTED、对应个人TRAIN列表、原VAL记录及752块支持；固定D44 EEG/target规范、三正仿射a,b和原初始化来源，0新增个人统计/标定。三seed各49项的−1评分与D44原始三分支缓存全桥，保留原始及固定尺度fused值。

完整逐epoch轨迹重算−1/最早严格最大选点、pat5/21轮停止、plateau调度与选点顺序，更新/窗口/输入点和每人尾批全量核计。检查最后实际epoch和完成后的next游标不混用、CURRENT/Adam更新计数与实际epoch数、seed/subject/协议/网络SHA、selected/last缓存对应权重与epoch。selected=−1时逐tensor精确等于该seed原共享起点；不得将普通torch保存容器的非科学序列化差异当作网络不同。所有真实Popen.wait退出0与自身PID/UID/startticks绑定，不以COMPLETED标志代替真退出。

## 完整保存预测重评分

只读服务器selected/last三分支物理FP64缓存和原49目标/固定mask，采用独立NumPy有限/精确零方差检查与Pearson/MSE公式，先块、再人、再宏；全147项selected与last，完整3分支分开，raw与固定a,b的fusedMSE分开。原norm和固定a,b仅读取，不重新估计。重新构成全部三seed selected固定尺度等权PERSONAL_E3，核完整逐块/人/五story/宏表；评分支持不因尾输入或模型改变。若selected与last指向同一缓存，可以读取一次并明确去重。

指标预设门 abs1e-10+rtol1e-10；原cached −1桥使用1e-12（不涉及新NN）。非finite/错维度/错块/错误单位不允许通过聚合掩盖。原NN不逐人全重放，不增加所有中间epoch预测缓存；轨迹按已保存标量审计，明确此边界。

## 有界前向点检

唯一预定人sub-001，3seed×selected/last各一个B8的原VAL record首批1920窗，最多6个B8调用/48输入窗；完全相同权重/缓存可去重并披露。复用冻结生产模型（不是独立架构实现），eval/no_grad，不优化、不重拟合规范/尺度、不新开test或音频。核三原始物理分支保存点与当前同权重前向，预设abs1e-5+rtol1e-5。该有限门适用于FP32前向，不能说成全EEG数值逐位重现。

审计自身4CPU/RSS4GiB/CUDA4GiB/新轻量根64MiB/600秒保护上限，GPU至少4GiB物理余量。完整正式矩阵及真退出后再运行，参数/预测/信号始终2203，Windows只有小JSON/CSV/报告。最后如实给检查数、最大误差、实际时间/有限范围及失败；不为通过放宽门或扩重复全科研计算。

## 科学与图文判断

逐seed共享→个人增益保留−1选择保障、原VAL反复暴露和不同窗口预算限制。PERSONAL_E3必须对强C6而非只对共享E；标量seed均值不能冒充波形集成。raw/固定尺度MSE反例、人/story异质性、local长感受野与共同训练分支的非因果解释、继承D44共享E训练与新增成本单列。全量负结果也必须交付。技术PASS、普通微调或单一集成都不等于SOTA/ICML创新，goal不能因此自动完成。
