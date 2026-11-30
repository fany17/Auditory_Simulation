# D29 结果验收

2026-11-30。完整147项拟合、真实退出、保存证据审计及选中权重的独立原始EEG复算均已完成。本轮技术通过；性能结论是个人Transformer开发r提高但未超过个人Sea-Wave，SS07及持续目标未完成。

| 层级 | 判定 | 实际依据 |
|---|---|---|
| Technical validation | PASS | 全147个实际fit、1253训练epoch、9240069更新、147项真实Popen退出、294个最终文件绑定、全部保存统计复聚合及147模型原始EEG重放通过 |
| Acceptance validation | PASS_WITH_LIMITATION | 作为完整匹配个人适配强参考有效；三seed均低于Sea-Wave，MSE均值亦较差，没有稳健超越或独立SOTA证据 |
| Parent consistency | PASS | 同PUB-01-S03_SS07公开TRAIN/VAL范围；原data/model/split/选点边界保留，无患者、新数据、旧test/外部重开或PR合并 |

## 保存证据独立检查

[独立审计脚本](../../../../../../scripts/pub_01_s03_ss07_personal_transformer_saved_audit.py)未导入D29生产代码、未构造神经模型、不读取信号/目标数组。它重算全部个人几何、严格选点含−1、patience/尾批、训练与验证计数，并重聚合全部CSV。147对检查点仅在2203解码，核对network形状/dtype/有限性、166项Adam计数、最终游标/历史/RNG材料、固定Ccap/统计引用及文件SHA。8个−1模型与原共享权重逐张量相同；没有声称恢复执行经过验证。

[SAVED_EVIDENCE_AUDIT](saved_audit_v01/SAVED_EVIDENCE_AUDIT.json)为PASS，133775项检查尝试中含2个预期拒绝反例；1253训练epoch加147起点共1400行、2256个选中块、441个人表行、294个对比与全部147成本行通过。原起点最大块误差2.22e−16。全部147项均patience5结束，8项原点回退。

审计覆盖294个SELECTED/CURRENT实际字节绑定，不将绑定本身冒称预测数值复现。[逐项审计](saved_audit_v01/CASES.csv)、[最终文件绑定](saved_audit_v01/ARTIFACT_BINDINGS.csv)、[继承成本](saved_audit_v01/INHERITED_COSTS.csv)均可复查。执行会话的独立实现检查是separate pass，不声称独立研究团队复验。

## 协调端原始EEG复算

[v02完成回执](coordinator_full_replay_v02/COMPLETED.json)与[真实退出](coordinator_full_replay_v02/EXIT.json)通过，覆盖147选中模型、147个完整record、2256块。真实100524输入窗、91500保留窗、1572次前向；r/MSE最大块差分别2.7756e−16/3.3307e−16，原1e−4门不变。

v01仅合成阶段的F.linear普通Tensor/nn.Parameter派发差异失败及其诊断保留。v02只修复复算包装，原1e−6合成门B1/B64两项误差为0，未重训或修改生产权重。合成回执201bf542…引用原模型文件；全量回执a9d8cc85…引用独立runner，是两个来源对象，非源漂移。真实推理使用functional实现和独立NumPy normalization/Ccap/Hann/指标，原类只在合成参照使用。

## 科学接受边界

个人Transformer r=0.214140595，较共享+0.031800655、较Sea-Wave−0.002445354；三个seed的后者差均为负。MSE较共享+0.001044221、较Sea-Wave+0.005277778。139项选中r改善与8项回退须结合原点可选的规则阅读，不能当独立泛化证据。

所有拟合5–17轮、未到21轮上限。best−last均值差0.012409642受选择本身影响；训练目标下降、VAL回落与人/story异质性只构成后续可检验线索。五个故事不是独立大样本，r排序不同不证明残差互补。没有依据延长D29预算、按个人挑模型/权重或扩大λ网格。

## 报告、图与材料

执行会话已逐张目视检查三张原图及两张新增纯标量诊断图，并在[完整中文REPORT](REPORT.md)逐图解释、交叉综合。图5标签初版拥挤，保留v01和同值排版v02；这不涉及训练或数值重跑。2600个轻量证据文件保存在[不可变ZIP](evidence_final/RESULTS_LIGHTWEIGHT_V01.zip)及其清单中，原始EEG、音频、权重、cache不回传。

协调端对最终中文解释、图表及下一提案的审阅由其单独回执记录。本轮接受度不等于持续goal完成；下一实验在具体矩阵与源码审定前不执行，旧D29/D27/D26/D28保持冻结。
