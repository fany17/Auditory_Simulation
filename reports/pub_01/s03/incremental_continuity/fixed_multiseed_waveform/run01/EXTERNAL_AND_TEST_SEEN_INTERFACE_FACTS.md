# D39 后续接口事实：旧外部与同人 test_seen

2026-12-03。仅查阅既有代码、轻量报告和 JSON，并在2203用标准库做人员/记录集合、既有块计数和路径存在性核对；未读取信号、目标、缓存数组或权重内容，0 NN、0拟合、0下载、0新成绩。本文件是可行性事实，不是测试执行协议。D39已封存正文与归档不变。

| 项目 | 已有支持与暴露 | 当前个人 C6 能否原样部署 | 最小合法接口与所检验的问题 |
|---|---|---|---|
| ds004408 v1.0.8 | 原19人×20条=380条，988合格60秒块、45,429原生192点窗；全部已经完成四个共享角色×3seed评分及后续审阅。不是未查看的新测试。20段音频来自同一部小说朗读，不能当20个独立故事/说话人。 | **不能将Sparr的49名个人模型指派给这19名新参与者**，两数据集的 `sub-001` 等只是各自命名空间，不是同一人。旧外部角色为共享 Transformer 的 P_FT*/Ccap/W/F，旧W是D9读出，**不是Sea-Wave**，也没有个人适配。 | 已存128→64通道模板算子和离线全record无标签gain可作为新共享系统的输入适配。三套共享T及三套共享W初始权重存在，故技术上可准备 **共享** T/W六专家、0新fit迁移；这评估另一共享系统，不是D39个人C6，且仍是已暴露外部的再评价。若要评估外部个人C6，必须先另定每人合法监督校准/评估划分并训练个人T/W，三seed×19人×2专家=114项个人fit；现有380条的旧全评分不提供未暴露确认集，本轮未授权该划分/拟合。 |
| Sparr旧 test_seen，与当前49人求交 | 原test_seen为69条/69人；交集是 **48条/48人，缺sub-001**。与D29全部426 TRAIN及49 VAL的记录ID、EEG路径交集均0。原mask内这48条有596合格3840点块、2,288,592有效点、24,963原生192点窗，无排除块。旧round01、D7和D10已对其评分，属于事后内部探索性支持。 | **可用原同人个人T/W选中权重，不需新的个人fit或标定**，但只能覆盖48人，不能补人或冒称49人完整评价。当前D39个人C6尚未在此得到新成绩；旧共享读出成绩不能代替其成绩。 | 对这48条一次固定六专家预测，保留原T/W、三C、T3/W3/C6及同一mask、原TRAIN norm、原T正仿射/Ccap变换；不选人、seed、混合权重或新epoch。这才直接检验当前个人C6的同人跨记录表现，但不是新的盲测/独立确认，也不是新人员泛化。实际读取/推理仍待协调形成具体冻结决定，本次仅元数据。 |

## 关键映射与支持

ds004408旧迁移用标准BioSemi128→BioSemi64球面样条模板（MNE1.6.1，alpha=1e-5），每条排除已声明坏道，再64通道CAR；无个体电极几何。原FP64 .5Hz一阶高通及64Hz重采样不是完整Sparr MWF流程。幅度gain为 `sqrt(mean(original_TRAIN_std²))/A_record`，`A_record`在整条共同长度 `[0,L)` 的EEG上求通道均值的时间方差平方根；不依赖目标，但使用未来EEG，属于离线/传导式输入适配。然后沿用原TRAIN通道norm。硬件物理gain与同步未独立验证，固定lag0；不能改称在线零校准。目标沿用固定brain_pipe包络与原物理评分，不新增目标/VAL拟合。把此算子用于共享W仍是待实现的迁移适配，已有旧T结果不证明W已通过。

test_seen交集的5个story人数依次为 `audiobook_2_2:22`、`audiobook_10_2:4`、`podcast_22:7`、`podcast_25:6`、`podcast_31:9`。每人仅一条测试记录，人与story混杂；各人仍有自己的既有TRAIN/VAL。原测试story与TRAIN story无交集，但前两个source_family（audiobook_2/10）曾进入TRAIN，26/48人的个人TRAIN包含对应family，所以不能称全source-held泛化。

原块规则是record-local原生192/hop96对称Hann支持，3840点完整块、至少3800有效点、有限且非常量目标；上述596块直接汇总已冻结mask，没有重新打开目标判断。先块内r/MSE，再人内均值，再48人宏平均。与D39的49人旧VAL/752块绝对分数不可当同一支持比较。

test_seen的T推理须保留**原全部69条的phase_offset和36,573个native192总窗坐标**，不能把48条重新编号；取每条 `readout_windows` 或 `(N−192)//96+1`，不要误用旧manifest的512点 `windows` 字段。现D29 `predict_record` 把完整phase窗数硬编码为VAL的30,500，**不能直接原样调用到test_seen**；需显式传入上述原phase总量，保持global64 batch形状、零填充位置、首4窗fallback与FP64 Hann。W保持CORE4096/halo124、原eval/precision。此处只是明确必要的薄接口修改，不改变权重或推理数学。

据原JSON和上述既有算法计数，48条×3seed将是144 T模型-record和144 W模型-record：T合计1,314调用、83,991输入窗（74,889保留，9,102零填充）；W合计1,800调用、7,623,909输入sample-times。它们是**未执行的几何预算**，不是耗时或性能实测；0新训练。六专家系统仍须披露相对两专家C的推理成本，不能当三份独立C6重复。

## 既有来源索引与核验锚点

- 旧外部范围/暴露：[PLAN](../../independent_confirmation/run01/PLAN.md)、[REVIEW](../../independent_confirmation/run01/REVIEW.md)、[EVALUATION_PROTOCOL](../../independent_confirmation/run01/EVALUATION_PROTOCOL.json)。旧协议SHA256 `5cb28c2cd219c25fc36ed5ea91d92572a9c6b61b0a3ae864a0f1fa5180cc76c5`；实际适配与模型加载源见 [adapter_v2](../../../../../../scripts/pub_01_s03_ss07_openneuro_adapter_v2.py)、[evaluate_v3](../../../../../../scripts/pub_01_s03_ss07_openneuro_evaluate_v3.py)。
- 当前个人cohort：[D29 INPUTS](../../personal_transformer_control/run01/INPUTS.json)，本地及2203实际SHA256 `f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c`。原服务器 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118/INPUTS.json`。
- 原test记录及块源：2203 `/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/SPARR_TEST_MASK.json`，本次只读JSON SHA256 `ffc8b151201e06c1b842e3ca896978cab6d5b7555fa7f61848f242d9928492c7`。旧暴露见[D10 REPORT](../../finetuned_internal_audit/run01/REPORT.md)及[REVIEW](../../finetuned_internal_audit/run01/REVIEW.md)；固定mask构造源 [eval_masks](../../../../../../scripts/pub_01_s03_ss07_eval_masks.py)。未打开旧成绩表来挑人或支持。
- 当前同人选中权重路径由[D30 source](../../../../../../scripts/pub_01_s03_ss07_fixed_fusion.py)绑定：T为 `s03_personal_transformer_control_20261118/fits/seed{seed}/{subject}/SELECTED.pt`，W为 `s03_seawave_seen_reference_20261106/formal/seed{seed}/personal/{subject}/SELECTED.pt`，均在SATA。推理接口见[personal_transformer_core](../../../../../../scripts/pub_01_s03_ss07_personal_transformer_core.py)、[seawave_seen_model](../../../../../../scripts/pub_01_s03_ss07_seawave_seen_model.py)和[data](../../../../../../scripts/pub_01_s03_ss07_seawave_seen_data.py)。本次未重新解码或全量重哈希权重。
- 共享迁移只核文件存在/大小：HOME `s03_incremental_continuity_20261101/finetune/native_P_seed{seed}/best_validation.pt` 三项各13,552,979B，SATA `s03_seawave_seen_reference_20261106/formal/seed{seed}/initial/SELECTED.pt` 三项各644,031B；seed固定1024/2026/31415。原T的TRAIN仿射/统计/Ccap在HOME `s03_finetuned_readout_transfer_20261101/seed{seed}`；沿用既有源，不把存在性核查称权重重放通过。

建议只把**48人test_seen固定个人C6复核**交协调审定，保留事后探索性标签；不以共享ds004408结果替代当前个人候选，也不在本轮开启外部个人训练。若目标要求真正未暴露的独立确认，两条既有接口均不能满足，必须另定科学证据来源；本事实表不自行扩大数据或实验范围。
