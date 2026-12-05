# SOTA性能目标与尚缺的强方法比较

2026-11-30更新：D27 Sea-Wave、D28 raw EEG ridge、D29匹配个人适配Transformer、D30固定融合与D31学习融合均已实际完成并核验。当前可比较的是同49人/752个60秒块的开发评分；各方法的训练预算、个人适配、时域访问和双模型成本仍不同，不能据同一评分便称所有条件完全相同。

| 已核验开发方法 | 三seed平均r | 平均MSE | 当前结论 |
|---|---:|---:|---|
| D29个人Transformer T | 0.214140595 | 0.243423110 | 完整个人适配强对照 |
| D27个人Sea-Wave W | 0.216585948 | 0.238145332 | 完整作者架构适配对照 |
| D30双Transformer TT | 0.224720245 | 0.240301849 | 固定循环seed混合，无拟合 |
| D30双Sea-Wave WW | 0.223545712 | 0.235999739 | 固定循环seed混合，无拟合 |
| **D30跨架构等权C** | **0.231533661** | **0.235785952** | 当前性能候选；三组合r均超过W/TT/WW，MSE对WW并非三组合都优 |
| D31常数K / 当前I / 历史H | 0.231444736 / 0.231317857 / 0.231420751 | 0.235849747 / 0.235978102 / 0.235896337 | 三臂三seed均未超过C，封存 |

来源：[D29独立终验](../../personal_transformer_control/run01/COORDINATOR_FINAL_REVIEW.md)、[D30独立终验](../../fixed_fusion_diagnostic/run01/COORDINATOR_FINAL_REVIEW.md)、[D31独立终验](../../reliability_fusion/run01/COORDINATOR_FINAL_REVIEW.md)。融合组合复用专家，不是新训练重复；旧VAL已经反复开发，普通集成也没有建立新方法贡献。完整DECAF/SHINE等同任务强对照、独立泛化和创新证据仍有缺口，不能把别篇论文的3秒/新刺激指标与本60秒已见人员VAL数值直接排名。下文2026-11-06的“Sea-Wave尚未完成”等是历史状态，不覆盖本段实测进展。

2026-11-30另完成[作者来源定向更新](PRIMARY_SOURCE_REFRESH_20261130.md)：SHINE仓库仍只有README；SDN-Net被试信息解耦与Contrastive PCC目标对齐均已有相关工作，后者为多说话人AAD，不能直接移植其成绩或虚构未被注意目标。本次未训练新对照。

2026-11-06，响应用户『有性能提升就行，核心目标是SOTA』。这是协调已核实的对照范围，不是新训练结果或全领域穷尽综述。当前任务是 EEG-only 连续语音包络重建；检索 Top-1、AAD 分类、MEG/语音文本指标不能替代本任务性能。

旧强 Transformer 的完整训练、FT 与 Ccap 是现有可核查锚点，尚不等于本任务所有公开强方法。D26 已完成三个完整方法的开发性能比较，历史机制仍是次级解释。此前反复开发的VAL与已经看过的test/外部结果都必须明确标注；不同数据划分的论文r不能直接与本项目开发r排名。

已有整臂开发候选继续保留。历史机制未成立不使实测性能收益失效；无历史的模型也可入选。下表直接引用冻结报告，不新增评分、拟合或选点，不表示已穷尽所有旧实验，也不改变D26三臂主比较。D27汇总时将它们列为历史开发参考，与同轮训练结果分开说明预算和选点差异。

| 已核实参考 | 三seed选中开发r | 相对同seed原锚点的平均Δr | 解释及限制 |
|---|---:|---:|---|
| 原FT+Ccap锚点 | 0.182339940 | — | 原共享模型，所有参考沿用其冻结指标。 |
| [D26 HH](REPORT.md) | 0.182767958 | +0.000428018 | D26 内按三种子固定 epoch 4 Ccap 的整臂均值入选。对锚点两正一负，全支持 MSE 增加 0.000197。 |
| D26 CC | 0.182476568 | +0.000136629 | 对锚点两正一负。与 CH 共用同种子预训练，完整监督链独立。 |
| D26 CH | 0.180811734 | −0.001528205 | 对锚点一正两负，三种子均低于 CC。 |
| [D22 B：当前预测＋历史预测后处理](../../output_query/run01/REPORT.md) | 0.184580904 | +0.002240965 | 三seed均提升；三组均选epoch0，末轮均低于锚点，活动MSE未改善。不能只报道峰值而省略回落。 |
| [D18 P：预测历史对照臂](../../preprojection_memory/run01/report01/THREE_SEED_MEANS.csv) | 0.184379162 | +0.002039222 | 完整P臂保留；20轮FT、旧固定Ccap/前缀和VAL选点不同于D26的固定5轮及新Ccap，不称同预算消融。 |
| [D23 S：无历史的当前预测非线性校准](../../memoryless_output/run01/REPORT.md) | 0.183899636 | +0.001559696 | 三seed均提升、全部60个已训练轮次高于锚点；选中r低于D22 B，活动MSE仍未改善。无历史不构成排除理由。 |

这些是同一反复开发VAL上的描述性候选，不是独立测试证据。各行保留整臂的全部三个seed，不跨方法挑seed拼接；历史机制、相关提升、幅值误差和独立泛化分别作结论。下一步强对照也不能仅战胜较低锚点便略去已存在的更高开发参考，更不能凭此宣称SOTA。

开发数据的独立性层级已另作[实际元数据核验](../../seawave_seen_reference/run01/COHORT_INTERPRETATION.md)：49名VAL被试均见于TRAIN，49条记录只涉及5个故事标识；其中29人来源家族已见、20人来源家族未见。完整story/audio_path/record ID均不与TRAIN重复，但本检查不是波形或源时间区间去重。保留原49人主指标和完整整臂，另列5个故事的描述性汇总；不把被试数量冒充独立故事数量，不据此声称独立确认或广泛跨故事SOTA。

| 方法 | 本次实际核实的一手依据 | 比较状态及限制 |
|---|---|---|
| raw EEG backward ridge/TRF | [既有SS01实测](../../../envelope_decode_20261011/REPORT.md)仅10人/93记录、另一split、稀疏9lags与record宏平均；它的旧test r=0.18191不能参与当前49人/752块排名，latent ridge亦不能替代raw EEG基线。 | [D28全量已完成](../../matched_raw_ridge/run01/REPORT.md)：同426/49及原752块，dense0..32 lag、固定九alpha、50统计拟合/450候选解。共享G r=0.097929267，个人I r=0.158231016；[独立统计、全部系数和得分复核通过](../../matched_raw_ridge/run01/COORDINATOR_RESULT_REVIEW.json)。二者均低于本表已冻结神经开发参照，但本项仅补齐经典对照；离线500ms EEG lead、个人适配及逐人VAL选alpha另列，不称精确mTRF工具箱复现或独立SOTA证据，确定性解不伪造3seed。 |
| Sea-Wave | 已实际核读正式PDF、表7/8及12份固定作者源码，见[完整审计与来源指纹](../../metadata_review/code_review/seawave_protocol_20261106/REPORT.md)。论文Small周期5与公开JSON周期4、FT损失/hop/入口存在差异；原开发test作VAL有明确split说明，不据文件名断言泄漏。 | 后续实际清单证明VAL49人均在TRAIN，故[D27固定为覆盖已见人适配的3个initial＋147个personal FT](../../seawave_seen_reference/run01/COORDINATOR_DECISION.md)。initial群体结果只作未globalFT参考，不冒称完整S2。已通过 [D26 接续准入](../../seawave_seen_reference/run01/D26_WAIT_ADMISSION.json)，两张卡的共享 initial 1024/2026 已启动。完整 D27 结果待 3 个共享 initial 和 147 个个人 FT 全部结束。个人适配与共享参数结果分列。 |
| DECAF | [原文](https://arxiv.org/html/2602.19395v1)直接研究包络；本地已有[固定公开实现审计](../../metadata_review/code_review/decaf_protocol_20261106/REPORT.md)，包括HappyQuokka、forecaster、动态融合和训练入口。 | 完整方法是候选强对照；现有自定义P-prior不能替代它。代码的teacher验证、普通预测历史、3/3.5秒及500ms对齐差异须落实到同协议，不能直接跑自动test入口或以oracle评分充当EEG-only。 |
| SHINE | [v2原文](https://arxiv.org/html/2602.23960v2)是30秒EEG、包络+10Mel联合目标，SparrKULee分配263/207/192；不同于本项目426/49和3秒局部权限。2026-11-06通过GitHub接口实读[作者仓库](https://github.com/xuxiran/SHINE)，根目录仅README，正文仍称代码待发布。 | 无现成作者代码可直接运行。若后续依论文实现，标明实现者及差异；不将3秒单目标删改版称完整SHINE。广义长窗重建SOTA主张仍需处理该对照缺口。 |
| DPT-Net | [ICASSP2026官方会议记录](https://www.cmsworkshops.com/ICASSP2026/view_paper.php?PaperNum=17226)及出版社提交的[Crossref元数据](https://api.crossref.org/works/10.1109%2FICASSP55912.2026.11464366)相互确认题名、作者、DOI `10.1109/ICASSP55912.2026.11464366` 和页码6796–6800；[实际元数据回执](../../metadata_review/code_review/dptnet_access_20261106/CROSSREF_METADATA.json)已保存。 | 目前未核全文和作者实现。2026-11-06正常IEEE文章入口返回HTTP202但未返回可读正文，Crossref无摘要，仅列出用于similarity-checking的staging链接，未据此推断开放全文。不能编造成绩、结构或排除相关性；后续需要可核验原文或作者实现，不重复用题名代替协议。 |

原文数字只用于定位强方法，不能构造跨协议虚假排行榜。尚未完成Sea-Wave/完整DECAF/SHINE的本项目同协议实测；也尚无充分证据称D26或现有锚点达到SOTA。

D26 最强整臂仍低于既有 D22 B 约 0.001813。HH 对 CH 和 CC 的整臂均值差为正，但两项仅在 seed 31415 为正，固定 HH 的 near−copy 小幅同向也只支持本模型的输入敏感性。Sea-Wave 正式对照已接续。完整 DECAF、SHINE 与可核的 DPT-Net 同协议结果仍待建立。该后续对照使用既有合法TRAIN/VAL，不自动重开旧test、外部集或新数据。SOTA最终主张的基准范围、测试用途和所有适配必须单独明确。

本次源码证据：SHINE README Git blob `49203188da940913dcc05f711a454933d0ea1974`；Sea-Wave commit `910138cdac01c58c007459711008ae4991757ff2`，12份文件逐个核对Git blob一致，见审计目录PROVENANCE。源码审计完成不等于训练协议已冻结或实验已完成。
