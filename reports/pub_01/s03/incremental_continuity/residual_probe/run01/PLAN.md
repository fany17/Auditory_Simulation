# D37 共享EEG残差探针：唯一正式矩阵

2026-12-03 · PUB-01-S03_SS07。按[实际协调决定](../../residual_spectrum/run01/COORDINATOR_NEXT_DECISION.md)实现，准备与纯合成已完成，本文落盘时真实EEG/cache仍未读取、正式probe尚未拟合。实际源一次执行审阅通过后直接唯一launch，无新的人类许可门。D35/D36图文和归档已完成，不重做频谱/专家NN；goal ACTIVE。

## 输入与问题

仅D33 fold0 HELD的85 CAL/49人/四audiobook family/三seed固定C=(T+W)/2，目标为`[y−C1024,y−C2026,y−C31415,y]`。前三项是各seed条件残差，直接目标y只一套共享映射。基础专家直接训练/统计已排除CAL family，但已有架构/预算开发暴露；HELD helper不等于原full C/K，普通ridge不是新神经方法或SOTA确认。

64通道×EEG[t+lead]的lead0…32，2112特征及不惩罚截距，未来最多500ms，不能称在线因果。raw EEG逐块FP64，不沿用D28或D33旧norm/系数，不先float32舍入；各实际TRAIN内重新计算列与响应统计，物理响应尺度代数还原，λ语义保持标准化特征的均值Gram岭惩罚。只使用D36原1153完整3840段、4,427,520点，全部最后lead32合法，最小record未来余量665，无裁头/尾填零、无Hann再混合。

probe全局共享，不拟合147个个人probe。外留book1/2时分别有15/5个评估人没有probe TRAIN记录，但可用共享映射，不拟合其统计或subject条件器。基础C仍是已见人员的个人专家，不因此宣称整个系统未见人泛化。

## 嵌套选择和输出

四outer逐family留出；每outer余三family各一次inner验证，12逻辑inner实际只有6个相同两family TRAIN组合，按完全相同人权重合法复用。六inner各九固定λ×四响应=216向量；四outer只解已选三残差加direct共16，实际10分解/232向量、逻辑448向量使用。固定λ=1e−6…1e2九值，边界胜出不扩网格。

每TRAIN人等权，人内每点等权，样本权为1/(该TRAIN人数×该人TRAIN点数)；每次集合重算。由record原始充分统计按这些权重合并，常量列系数0、常量响应返回TRAIN均值，不除零。列/响应尺度、截距仅TRAIN，不将outer或inner验证统计用于变换。

inner先汇每人合法段r/MSE再人等权；残差λ用三个`C+预测残差`物理r再等seed平均选**同一λ**，direct y单独按同物理r选λ。严格r相同才用较低MSE、再较大λ，无epsilon排序；不选残差自身r、test最佳λ/seed。全部inner选择保存并冻结后，才建立和评分outer四列缓存，不生成outer全λ得分表。

11条外层规则：原C三seed、C+TRAIN残差均值三seed、C+EEG残差三seed、直接EEG→y、TRAIN y均值。相同1153段/49人，真常量预测r=0且单列退化，非有限拒绝；截距控制与C的分段r必须数值相同。相对C及截距的差、所有inner候选/人/段、outer人/family/seed和负结果完整保留。

## 流式预算和保存边界

85个2112² FP64下三角Gram常驻RAM，合计3,033,169,920 B；不存1153段Gram、不实体化74.81GB全设计、不写磁盘特征统计缓存。inner候选流式XW，逻辑验证13,282,560点次/478,172,160候选标量；outer四列净141,680,640 B。实际232个raw系数向量含截距3,921,728 B；TRAIN列统计/响应均值、inner/outer系数和OOF均仅2203。

单进程16CPU、RSS16GiB、wall4h、新根256MiB、SATA保留64GiB为保护上限非ETA。逐record输入/矩、inner/outer进度与原PID/UID/startticks、CPU/GPU空绑定、numpy/scipy实际版本入账；实际原始唯一点、重复特征访问、下三角乘积项/完整等价Gram、10分解/232向量分别计数，复用不是免费训练。

fresh-only，无resume/自动重试。父持实际Popen并wait；正常退出和资源/TERM异常路径都写真实EXIT，已有EXIT1不覆盖。CSV关闭使用共享幂等close，避免D36重复关闭缺陷。原始矩只留RAM，进程释放不是文件删除。模型/统计用独立NPZ、OOF四列Numpy文件，所有参数/预测留服务器；本地只保存代码/协议/标量表/图文/身份，禁止泛JSON导出训练参数。

## 实际准备与冻结

唯一根：`/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_probe_20261203`。正式input_v02四源、PROTOCOL_V01 SHA `b9db6092608fb4970646e26f122a630b79ace6d94859be533470494716482ecc`，255输入stamp/15源与小资产；EEG沿用生产者已有stamp不重hash大载荷，170个HELD wave/mask首次实际读取核原SHA，IS/VAL/test/外部不读。

首input_v01纯合成实际PASS0.254801秒；协调指出异常路径应额外落真实EXIT后，仅driver保护/回执版本改为input_v02，原core/synthetic/run三源字节不变，input_v01和V01回执保留。V02纯合成实际PASS0.122581秒：加权增广ridge系数最大差4.3538e−10、物理预测3.5527e−15、正规方程1.0547e−15，预定合成abs2e−9/rel2e−7和评分abs2e−12/rel2e−11不变；正规方程门1e−7×max(1,|rhs|)。两次总72个mock向量只属纯合成，真实EEG/cache/probe fit/NN均0。

合成覆盖非等人员/记录长、流式矩、九λ加权增广LS、常量列/响应、截距与λ标度、lead顺序/末边界、6集合复用12逻辑、三seed共享物理选点/严格tie、常量评分/截距r不变及真实TextIOWrapper双close幂等。未做真实数据pilot。正式资源forecast227,765,120 B低于268,435,456 B，实际仍受硬边界监控。

完成后协调独立复算选择与全部11规则缓存评分，并按预定每family首record首段从原EEG/保存系数点检四输出，不重复整套fit。阳性只支持该HELD/短延迟线性函数类的探索性残差预测，full C/K迁移和独立泛化仍缺；阴性也不排除全部EEG信息或自动扩大窗口/网络。正式结果尚未产生，不预写PASS或性能改善。

## 正式启动事实（2026-12-03）

上述准备期未启动描述为历史状态。协调最终实际审阅已通过并绑定本协议，自有14文件commit `5e9d635`、push真实exit0后，原input_v02唯一launch成功。supervisor PID3535827/UID1012/startticks152524728，worker PID3535828/UID1012/startticks152524732；自身PREIMPORT/STARTED记录CPU0–15/OMP16/CUDA空及协议b9db6092，已实际进入MOMENTS。未重复pilot、未读取中途性能改动矩阵；全部结果/退出和独立审计仍待完成，不预写性能或PASS。

## 完整终态

原唯一正式运行已完成，真实worker Popen.wait exit0/监督通过；10分解/232实际向量，全部11规则/1153段/49人。wall339.326366秒/CPU4946.644835秒/RSS5299261440B。C均r .228002553475，C+EEG .227842088910，三个seed及四family均负，不保留为性能改进。协调预冻结独立审计105771检查最大差1.165734e−15、真实EXIT0；范围为全部标量/选择/外层缓存与预定4个EEG段点检，非全数组/重拟合。完整范围和成本见REPORT/REVIEW。当前只收束结果图文和归档，不启动下一矩阵，goal仍ACTIVE。
