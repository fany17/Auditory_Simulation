# D36 执行与科学自审

2026-12-03。独立数值审阅见[协调结果](COORDINATOR_RESULT_REVIEW.md)与[有限audit原回执](coordinator_audit_v02/COMPLETED.json)。当前五canonical图已逐张实际查看，图3/4使用仅布局订正V02；完整有限正文供协调实际终验，不由执行者代签。

## 真实状态：计算完成与退出失败不混写

原worker3528920完成全部680 cache身份/340 mask、85record/49人/1153段×两来源×三seed、18组合与48,426段带行。科学恒等117996检查、maxabs1.665334537e−16，预设abs2e−12+rel2e−11不变。它已成功关闭全部表并写COMPLETED；finally再次关闭时flush closed TextIOWrapper报错，原真实EXIT1，原FAILURE、stdout、SUPERVISOR_FAILURE/源码和所有表不覆盖。

只读finalizer3530181核18表finite/NA/行数、48426带键/6918段键及所有表SHA，真实Popen.wait EXIT0；不读cache、不重FFT、不新NN/fit。它没有将原进程改称EXIT0。幂等close补丁仅保存在新finalizer并做内存TextIOWrapper合成。首个StringIO模拟不能复现实际文件语义而失败，旧源/V01_FAILED保留；没有隐去这次纯合成错误或把它说成正式重复计算。

后处理V02要求原计算COMPLETED、原EXIT1与新finalizer真实EXIT0和封表身份共同成立；原V01仅正常退出门的未执行report源保留。当前验收是联合证据有限通过，不是宣称原科学程序正常退出。

## 数学、支持与完整性

3840/64Hz/固定对称Hann、rFFT的单边fold和Parseval标度明确；target/prediction/residual功率齐全。残差去均值前的偏差、偏差平方均值与raw MSE单列，不混成全局均值平方。谱相关先汇交叉/自功率后计算，是有符号相关而非MSC；所有比值分母0为NA，当前各表NA均0。未按结果更改频段/人员/seed/偏移、未拟合频带权重。

原mask有效4,591,702点，完整段4,427,520点、余164,182；49人13–37段全部覆盖。四family660/299/40/154段，不冒称其他held名单family有实际数据。主宏平均先人内等段、再49人等权；family条件均值仅对贡献人员，fixed49贡献则按原人内权重相加复原宏能量；LOFO的34/44/49/49人支持和名单明确，不假称同人数独立留组实验。

独立audit_v02真实通过760356检查、最大差1.110223025e−15，固定abs2e−11+rel2e−9。仅预定24个原cache段重新FFT/偏差，另对全部6918段CSV关系及所有发布record/person/family/fixed49/LOFO/宏表复聚合；不是全原cache谱重算或专家NN重放。audit仅修就绪门以接受原EXIT1+finalizer EXIT0，原数值门和点检范围不变。原audit_v01及新v02源保留。

轻量ZIP46原文件+1清单，7,219,741 B、SHA ab99536c…，CRC/每文件大小与SHA已实际通过；原失败及收尾证据完整入包，V02图3/4另增补。没有NPY/NPZ/PT、信号/预测波形、FFT缓存或权重/norm/a,b回传。

## 图文与科学解释

五图的对象、轴、来源、种子、family分母及raw/加窗指标在REPORT逐图解释。图1对数纵轴且各panel范围不同，浅线完整显示3seed，不用视觉坡度或无置信区间的曲线作显著性证据。图3/4原长纵轴标签裁切，V02缩短标签/统一raw MSE轴，不改表或任何科学计算；两版都保留。

HELD C总残差/target功率比0.960476562，IS0.883400442，前者三seed一致较高，49/49人员来源对照方向相同。两个来源的训练规模、预算/终点和暴露不同，不能精确称泄漏因果量。高残差谱相关含共有−target项，尤其高频预测功率极小；它描述共同误差，不证明可从EEG学习，更不授权频域loss/门或新框架。没有计算新的VAL主分数，不能把本CAL误差比与旧r0.2315相互换算。

### 判定

| 层级 | 状态 |
|---|---|
| Technical | PASS_WITH_LIMITATIONS：原收尾EXIT1保留，独立只读收尾EXIT0、有限数值审计EXIT0；非原进程正常退出 |
| 交付验收 | PASS_WITH_LIMITATIONS：原18组合、全表、有限图文和故障完整透明；没有新增强方法成绩 |
| Parent consistency | PASS：SS07公开CAL缓存、0新NN/fit/校准、无旧VAL/test/外部/患者/新数据或PR合并 |
| 持续科研goal | ACTIVE：尚缺残差的合法EEG可预测性与超过C/K、独立泛化和创新证据 |

下一步仅[时延线性探针可行性](NEXT_SCOPE.md)：JSON条件预算，不读新数组、不拟合，实际lag/正则/终点由协调另写决定。本轮不能因高共有误差自动追加新训练。
