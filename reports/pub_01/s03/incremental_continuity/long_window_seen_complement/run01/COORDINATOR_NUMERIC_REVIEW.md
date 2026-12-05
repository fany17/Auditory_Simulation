# D47 独立实际数值审阅：相关性增益保留，MSE迁移失败

2026-12-04。原V02唯一正式run完整真实EXIT0，结果前冻结独立审计也真实PASS/EXIT0。七系统同48人/596块/2288592点，禁止把旧seen的当前阳性称新独立SOTA。

| 系统 | 人宏r | 物理MSE |
| --- | ---: | ---: |
| T3 | 0.209739669131 | 0.270693021142 |
| W3 | 0.201594871151 | 0.268679945288 |
| E3 | 0.207774102715 | 0.300715999774 |
| C6 | 0.217269384528 | 0.266400897174 |
| ET6 | 0.222680255231 | 0.275727763869 |
| EW6 | 0.217646432151 | 0.277161380797 |
| ETW9 | 0.224191628218 | 0.270785689017 |

对C6，ET6 Δr+.005410870703、ΔMSE+.009326866695，38人r升/10降，但39人MSE更差；EW6 +.000377047622/+.010760483623，26/22人r，42人MSE更差；ETW9 +.006922243690/+.004384791843，45/3人r，30人MSE更差。全部三新公式整体MSE不胜C6。ET6/EW6五story的MSE全部更差；ETW9仅book2_2略降，其余四组MSE升。EW6在pod22/31 r下降；ET6/ETW9五组r均正，但仍人/故事混杂。不得根据这些成绩调整尺度、比例、checkpoint或增加支持。

实际生产worker3686082/UID1012/startticks160231202，原parent3686081；COMPLETED、真实Popen.EXIT0与SUPERVISOR_EXIT均核。科学12.307193553秒/CPU7.388956018、父wait12.982747550；E forward2.485229424/权重加载1.559019361另记。先全1788旧T3/W3/C6桥（r/MSE最大1.6653e−16）才新E；144模型record、561B8/3825窗/7344000点、48EEG和96原cache精确，0新T/W NN、fit、校准、独立target、其他21seen、heldout/外部数组。单E3新NPZ19246798B/payload19235256B，SHA bb0e0c49…，保存来源绑定完整。

独立source `7b5ccab9c5f0b648d8adf4e5bf7512e1a281857db840d4c5cffb53e472287f3e`、结果前FROZEN e408e0aa…未改。worker3686384/UID1012/ticks160236044，真实Popen.EXIT0，**161073检查**全部4172块/336人/35story、14宏/672人/70story、1788桥及全部144来源/成本。保存score最大差3.330669e−16，原abs1e−12不变；只sub-002三seed首B8共3调用24窗、E3首15360点最大差2.220446e−16，原NN atol/rtol1e−5不变。独立直接公式与评分，不导入生产loader/融合/评分；NN复用原D44模型定义，不声称独立架构实现或全EEG重放。

审计科学2.077753398秒/CPU2.293573156、父wait2.567840080，RSS1083211776B/CUDA159383552B，0新fit/尺度。原[COMPLETED](coordinator_audit_v01/server_mirror_v01/COMPLETED.json) SHA feef7010fa39b2c6da5d801bf5839497f9ed8f5e80f8c61e5391bf9473dc847c、[真实EXIT](coordinator_audit_v01/server_mirror_v01/EXIT.json)及[镜像回执](coordinator_audit_v01/MIRROR_RECEIPT.json)均逐字节核。无失败、重试或容差放宽。

技术PASS；性能为r正向候选/MSE负向取舍，goal ACTIVE。先完成完整图文/全表/全部反例与成本归档；当前不追加科研或在旧seen追分。全文/图终验另记，不将数值审计冒称全部交付完成。
