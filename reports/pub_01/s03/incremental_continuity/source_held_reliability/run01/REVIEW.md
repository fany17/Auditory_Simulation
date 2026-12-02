# D33执行验收与证据边界

2026-12-02。实验矩阵完成；研究目标未完成。执行者报告审阅与协调独立数值审计分开记录，不以成功退出代替科学验收。

| 层级 | 结论 | 实际依据 |
|---|---|---|
| 生产完整性 | PASS | 297专家/2730epoch/16,936,359更新；18门控/90epoch/12,600更新；90规则/67,680块/4,410人表，全部原队列自然退出0 |
| 协调独立保存/缓存数值 | PASS | 独立297状态、90门控epoch、134物理记录/510来源seed CAL记录、全部评分；最大block r差6.328e−15，预定1e−8；0专家NN/optimizer |
| T恢复路径 | FAILED / DISABLED | 原V01严格和V02相对矩门均失败；V03禁止T resume；本轮全部T固定起点新建。禁止把fresh-start-ready写为恢复PASS |
| 人群/来源/部署完整性 | PASS | 原49人/752块/共同Hann支持；HELD/IS×FULL/HELPER完整，不按seed/人/story选权重；旧FULL固定控制误差0 |
| 成本口径 | PASS_WITH_LIMITATIONS | 原始worker主体与Popen/完成至回收凭据间隔分列；277.141 worker小时≠42.44日历小时；文件mtime差仅是等待代理 |
| 本轮科学接受 | PASS_WITH_LIMITATIONS | HELD-K三seed双指标小幅改善；I有MSE退化；H未过常数/归零干预门；K均r收益依赖book5_2，不能称SOTA/创新 |
| Parent consistency | PASS | 仍属PUB-01-S03_SS07公开EEG方法范围，旧test/外部/患者关闭，无自动新fit、下载、测试调参或PR合并 |

## 技术核对

冻结协议V03 SHA `504c963102480c46e73369b08b62810ac9cf71b8f31b3e95d427d5f684a804c2`。执行器四源保持原字节；报告源不进入原source_files集合，不改科学代码。CAL85预测→18门控全部冻结→VAL49预测顺序已经由协调核对，计算/选点边界不因结果改变。

完整轻量ZIP共4363成员，全部4362清单项SHA逐项一致、ZIP校验无坏成员。被展开的40项阅读材料与ZIP源一致；没有PT/NPY/NPZ、FINAL_GATE、STATS、个人校准常数或原始alpha表。服务器保留原矩、权重、缓存及失败；本地只有标量/静态图/代码/路径身份。全部297专家COMPLETED、2730epoch、worker实际PROCESS/STARTED/EXIT，以及90门控epoch/18完成状态均在轻量包可查。

执行者已实际查看七张PNG：标签、坐标、图例、范围与原表一致，未把seed散点/极值线当置信区间。每张图均有正文解释，图5明确在线按窗加权目标不同于固定权重整epoch评分；图6明确K箱体不表示个人适配；图7明确延迟reap不表示GPU训练。人员bootstrap是事后探索描述，无共享story聚类/多比较校正，且留一book5_2即翻负，正文已显式呈现。

协调缓存审计的错误elapsed_seconds不用于计费；原回执保留，以TIMING_CORRECTION中外层58.961282秒、CPU62.744191秒为准。该审计未重放原始EEG→专家NN，独立数值PASS只覆盖其明确检查范围，不冒称神经网络映射独立复现。

## 科学结论

HELD-K是保留的极小性能候选：FULL均r0.231595782112，相对C+0.000062121074，MSE−0.000040714741，3/3 seed方向一致。31/49人相关提高，但story分布不均；去掉book5_2后相关差−0.0000150231。它是1参数常数调整，不能作为时间连续机制或ICML/NeurIPS方法创新。

HELD-H相对K/H0平均相关下降、MSE上升；相对I虽MSE较好但相关平均较差，且未稳定超过H_PERSONAL。旧IS三臂均低C；HELD较IS较好与校准残差更诚实这一解释相容，专家训练组成/预算/选点仍混杂，不作唯一因果解释。HELPER的自有C更弱，不能以其改进替换FULL强对照。

协调已实际通读本REPORT/REVIEW/NEXT_SCOPE并逐张查看七图，独立从原PEOPLE表复聚合49人K−C及去book5_2敏感性，均与本报告一致；图文科学审阅为PASS_WITH_LIMITATIONS，实际结论已补入[协调终验](COORDINATOR_FINAL_CACHE_REVIEW.md)。没有因此重复缓存审计或NN。持续goal仍ACTIVE。下一方法的代码/预算准备见[新协调决定](COORDINATOR_NEXT_DECISION.md)，不自动追加本轮alpha网格、gate特征、轮数、分折或旧测试。

[完整报告](REPORT.md) · [协调独立数值审阅](COORDINATOR_FINAL_CACHE_REVIEW.md) · [下一范围](NEXT_SCOPE.md)
