# 旧test_heldout：同一共享系统可部署接口

2026-12-03。本页仅既有源码/JSON和文件stat：0数组内容/头读取、0NN、0fit、0新成绩；不放行该test读取。D41全文/原矩阵已结束，不据旧外部结果改权重、norm、gain或lag。

**可复用D10已完成的FT缓存，因此无需新T encoder/head。** 当前共享T的三套epoch4 checkpoint，路径与SHA均逐项等于D10 `PROTOCOL.json/checkpoints`，也等于D41旧外部三T。原TRAIN norm、正仿射、TRAIN_TRANSFORMS与Ccap系数源相同。模型接口不依赖个人ID；同一三共享W initial可直接处理未见人的原64通道输入，不需把个人49人模型映射至13人或拟合个人参数。

| 核查项 | 实际接口事实 |
|---|---|
| 人员与原划分 | 协调既有JSON核75条/13人；原426 TRAIN及49 VAL的人员和record交集均空。相对该训练fold属于未知人，但这些测试早已在round01/D7/D10评分，仍是POST-HOC INTERNAL EXPLORATORY，非新的盲测/独立确认。来源family不能由人不相交推成全未见。 |
| 原支持与phase | 原SPARR_TEST_MASK的1172合格3840块/4,500,405有效点，record共同长度4,630,357；9个目标文件，完整heldout phase 48,119 native192窗，offset/顺序固定，不与seen重新拼phase。详见[原独立几何](COORDINATOR_HELDOUT_GEOMETRY.json)，本次不重算。 |
| 可复用T缓存 | HOME `/home/fanyu/auditory_simulation_m6a/pub_01/s03_finetuned_internal_audit_20261101/seed{seed}/test_heldout_latent.npy` 和 `test_heldout_P.npy`，seed1024/2026/31415。三原COMPLETED各登记该phase的Z/P路径；原CACHE_BRIDGE登记48,119 native/global64及完整75 record桥。 |
| 缓存schema/当前stat | 每seed Z的原FP32[48119,8,192]为295,643,264B，P的原FP32[48119,192]为36,955,520B；六文件当前存在、大小与冻结生成式一致，共997,796,352B。shape/dtype来自旧source/receipt，未打开NPY验证。当前mtime分别为seed1024:1793523797058452076、2026:1793523845112454133、31415:1793523893602456207（每seed两个文件相同）。 |
| 严格缓存身份边界 | D10原原始FT/VAL/Decoder桥及独立缓存审计曾通过，支持该缓存的合法来源；本次只核同权重/同phase/source及stat。D10 seed COMPLETED只登记路径，不像D41外部CACHE_PATHS另存Z/P历史SHA，不能声称已逐历史gold SHA复核。未来应冻结当前六cache实际SHA/stamp、用旧D10三Ccap的全部3516块r/MSE桥接，再新W；原未见人测试来源不因当前cache存在就变成新独立确认。 |
| 不可混用的旧资产 | `s03_incremental_continuity_20261101/final_latent/seed*`为旧非FT encoder，D10 inventory已明确与完整FT checkpoint身份不同；D41外部45429窗的Z/P也不是此heldout phase。不得取它们替换上述D10 FT缓存。 |
| W新增计算 | 同D41三共享D27 initial SELECTED epoch76/76/103、原norm/Small/eval/CORE4096-halo124；D27原只TRAIN/VAL，其旧结果不能代替本heldout W，需一次225 model-record/3498calls/14,702,775输入sample-times。无新权重、fit或校准。 |
| T预算 | 从旧缓存固定FP64读出144,357个native窗，新增T NN为0；原“若新提T”2475calls/158373输入只是上界，不是必要新增调用。保持原48,119 phase与首4窗回退，先原T完整3516块桥，不选择其他读出或根据新结果换来源。 |
| 规则/输出缓存 | 原六单专家、三C、T3/W3/C6共12固定波形规则；14,064块/156人/五配对65人。七列FP64+原boolmask NPY为263,949,549B，不存12列冗余预测。总体按原块→人→13人宏，记录数不同不改成人内等record。 |

原输入是Sparr已处理64通道与原TRAIN channel norm，**不套用D41外部128→64算子或全record gain**；目标保持原Sparr包络/支持，没有借新test校准。W三权重、T原读出及其继承成本与D41相同，不用个人FT。T/W不同局部时间权限及更多专家成本继续披露，一套C6不是三重复。

未来唯一可执行方案是：保留原75行/phase，固定T旧Z/P只读重建及旧三Ccap全桥，再W一次，全部12规则/人差/故事异质性报告；不追加旧test权重、lag或统计搜索。当前仍只元数据准备，具体读取/预算/源码按协调下一决定冻结；本页不自动启动评价或扩架构/数据。

来源：2203 D10 `PROTOCOL.json`（SHA `14b2cedd0df026637624afbc63004c3803644d420e7966bad234cab33babb78e`）、三seed `COMPLETED.json`及 `test_heldout_CACHE_BRIDGE.json`；[D10 REVIEW](../../finetuned_internal_audit/run01/REVIEW.md)、[生成源ft_audit](../../../../../../scripts/pub_01_s03_ss07_ft_audit.py)、[原inventory避免误用pre-FT latent](../../../../../../scripts/pub_01_s03_ss07_ft_audit_inventory.py)、[当前D41协议](PROTOCOL_V02.json)。本次只读取上述元数据/代码，没有读取缓存或新分数表。
