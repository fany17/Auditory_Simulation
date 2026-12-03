# 共享ds004408固定六专家：旧缓存接口与预算

2026-12-03。仅既有源码/JSON和文件stat核对，**0数组内容、0NN、0fit、0新成绩**。本文件记录决策前的metadata事实；随后[具体D41决定](COORDINATOR_NEXT_DECISION.md)已授权唯一实现及缓存身份核验，正式执行仍按实际源审绑定。唯一可执行候选是复用三共享T的旧Z/P、原FP64 Ccap/Hann重建物理输出，加三共享Sea-Wave W一次推理，再评分固定12规则；不新训114个个人模型。

**所检验的是另一个共享C6系统**。ds004408全部19人380条/988块已曾评分，旧外部“W”是D9 Transformer读出，不能充当Sea-Wave结果，也不能把共享结果冒称D39/D40个人C6的外部确认、新盲测或SOTA。原49人个人checkpoint不能按编号映射到外部19人。

## 实际身份及可复用对象

服务器旧根为HOME `/home/fanyu/auditory_simulation_m6a/pub_01/s03_openneuro_confirmation_20261102`，缓存根为SATA `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_openneuro_confirmation_20261102/caches`。原 `EVALUATION_PROTOCOL.json` SHA256 `5cb28c2cd219c25fc36ed5ea91d92572a9c6b61b0a3ae864a0f1fa5180cc76c5`。每seed的 `evaluation_seed{seed}/CACHE_PATHS.json` 记录完整Z/P SHA、该协议SHA、FP32和45,429窗；`COMPLETED.json`与`Ccap_METRICS.json`均在，后者passed、0失败、完整380记录。**未发现持久完整T物理wave清单**，旧实际源只存Z/P，再当场读出/评分。因此方案是重建读出，不是假定已有六列物理波形。

三套旧共享T在HOME `s03_incremental_continuity_20261101/finetune/native_P_seed{seed}/best_validation.pt`，各13,552,979B，均epoch4。对应norm、TRAIN_TRANSFORMS、P_FT_BASELINE正仿射、Ccap系数的旧协议source_pins，逐项等于D40已实际核过的共享起点依赖SHA。本次只比较既有清单身份，不重新解码权重/系数。新T列明确对应原强 `Ccap`，不是只用P_FT*。

| seed | 共享T checkpoint记录SHA256 | 共享W initial SELECTED记录SHA256 | W原选中epoch |
|---|---|---|---:|
| 1024 | 9abba8fb2c7875df066b11171a1dc81a7ec956c0aa9698252d9ce55b0525fde2 | 171623f3833a1957d930114ad9387cf9ed75edc9ebc4bba92e0e1967a258b406 | 76 |
| 2026 | 24814ea35ecbf17ef16f4ae09f0d391ed00c848950767f241f36ae697402cde4 | 05665bb30afd3edb76b3c46f3b3d426bb330ddbb3b2c5bcf4f20569b2ae8dc84 | 76 |
| 31415 | 68273b469ca01fdec51b74632d638c37e61a1c49424532724e65b11454a763a9 | 86b594815dd1dbcc9f832f0891179c45aa7e21cdfa7fc156779709ae95e119a1 | 103 |

三共享W为SATA `s03_seawave_seen_reference_20261106/formal/seed{seed}/initial/SELECTED.pt`，各644,031B；各原COMPLETED标明initial/passed及上述SHA/epoch，当前stat均存在且大小吻合。它们不是personal目录，使用原150,433参数Small模型/dropout .2配置并eval，原author `EEGWaveRegressor.py` SHA `bac621abfd5c4553d9b4be790da7e5af81d26932ee3e0dede86564503950f0f0`，原CORE4096/halo124连续接口。正式准入需按冻结receipt核实际W字节及cache身份；本次未把stat核查称字节或前向验证。

旧cache每seed为 `caches/seed{seed}/latent.npy` FP32[45429,8,192]、279,115,904B，以及 `P.npy` FP32[45429,192]、34,889,600B。六文件总942,016,512B，当前stat均与由原schema推得的NPY字节数相等；**未读取NPY头或内容**，shape/dtype来自旧可信清单和冻结生成源，最终内容验证属于未来具体执行准入。

| seed | latent.npy原记录SHA256 | P.npy原记录SHA256 |
|---|---|---|
| 1024 | f4f1de18c67a4124cec812b1f73c39aab45bf0b14072b418227aecfed8e218c0 | a5bad63b94de35df342d0f097706c9af3f09ab40ffe921e8cb00dcd05f0d8682 |
| 2026 | 2faa270a27504cb215de88294e2d6a7140104c187e69a0695359e71c24244d4f | f415bdbffe73defd0c5d2e96aa1bee328f1da2fb392c684f6f96d365ab9eda4d |
| 31415 | 9dcfa0babea42c9c05c6f9bb13238a91f806e83d269e2b7c6e7b609df14d3616 | 0ecd06e094293316ee3ea6503949e27eced63b07ca511ac72a5217c0bd7fb703 |

## 唯一实现路径与不改变的契约

按原380行顺序、record-local offset/count切旧Z/P，调用原 `openneuro_scoring.readout` 的FP64 Ccap分支：正仿射、归一化latent/P、归一化latent的平方项、原3264→192系数/bias和首4窗fallback均原样；再原192/96 Hann融合。没有新encoder/head/完整T NN，FP64固定线性读出及融合计算另记成本。先与旧三Ccap各380记录/合计2964原块分数复核，不能用新平均结果反向挑T来源或精度。

W读取旧已预处理FP32[64,N] EEG，使用同一原TRAIN通道norm，再原连续W一次推理。已有处理结果380文件合计1,129,921,792B（本次仅stat）；不重复原128→64空间模板、.5Hz高通、64Hz重采样或380个gain。原gain来自整条共同长度EEG，使用未来、无目标，是离线/传导式适配；非因果零校准，也不是新个人监督适配。原模板无个体电极位置、物理硬件gain仍未验证；固定lag0不证明硬件同步。W没有额外仿射/目标标准化或外部监督拟合。

原20个目标、19人380记录、988完整块及原Hann有效mask保持；先块→人→19人等权，不能把380记录当独立人。六单专家/三C/T3/W3/C6共12规则，五个固定C6对三C/T3/W3配对，一套C6不是三seed重复。380条均来自同一小说朗读的20片段，不能按不同来源故事扩充独立证据。可用每人原20条覆盖作描述，不添加性能选点、时移或调权。

## 精确几何与资源建议

| 项目 | 仅元数据预算，尚未执行 |
|---|---:|
| 原记录 / 人 / 目标唯一文件 | 380 / 19 / 20 |
| 原完整块 / 有效评分点 | 988 / 3,793,445 |
| 共同record点数（未丢原tail） | 4,413,567 |
| T复用native窗，三seed合计 / 新T NN | 136,287 / 0 |
| W模型-record / 调用 / 输入sample-times | 1,140 / 3,534 / 13,830,879 |
| 全12规则块 / 人 / 配对个人行 | 11,856 / 228 / 95 |
| 七列FP64+bool mask，760个NPY含header | 251,670,599 B |
| 旧六Z/P文件，不新增复制 | 942,016,512 B |

可沿D40单worker四CPU/单空闲L40、RSS8GiB/CUDA4GiB、root512MiB/保留64GiB、wall1200秒作保护建议。最大record12937点、133原生窗，按record/seed流式重建读出，旧Z/P用只读mmap，不将942MB全复制到新根；只保留七列波形/原mask及manifest，约240MiB，加轻量表/图/源仍在512MiB内，原cache不删不搬。上述限额不是实测ETA，正式实现冻结前需再次核实际空闲资源。

最近同原W接口的D40实际1800调用/7,623,909时点用9.641924秒；按调用或时点线性约19/17.5秒仅是粗推，短record/调度/IO差异不能当完成承诺。旧完整外部每seed科学wall约33.869/33.643/28.029秒含T NN、四角色读出与诊断，不能抽成纯Ccap重建耗时。本候选T读出及全部评分必须实际单列，不把0T NN写成0计算或0继承训练；无需新增真实pilot来估时。

## 紧凑源索引

- 原协议/历史边界：[independent_confirmation EVALUATION_PROTOCOL](../../independent_confirmation/run01/EVALUATION_PROTOCOL.json)、[REVIEW](../../independent_confirmation/run01/REVIEW.md)。原source_pins含norm `2ed88be6c5d2279a65276e20d20fc3725d2d7e21185a90452886b367759784d8`及各seed读出统计/正仿射/系数；与本轮[D40 PROTOCOL](PROTOCOL_V01.json)共享起点字段一致。
- 原持久化/复算接口：[evaluate_v3](../../../../../../scripts/pub_01_s03_ss07_openneuro_evaluate_v3.py) 的CACHE_PATHS写入及逐record `scoring.readout/measure`；[scoring](../../../../../../scripts/pub_01_s03_ss07_openneuro_scoring.py) 的固定readout/fuse；[adapter_v2](../../../../../../scripts/pub_01_s03_ss07_openneuro_adapter_v2.py) 的完整record gain及固定TRAIN norm。
- W原源：[seawave_seen_model](../../../../../../scripts/pub_01_s03_ss07_seawave_seen_model.py)、[data](../../../../../../scripts/pub_01_s03_ss07_seawave_seen_data.py)，仍用服务器冻结input_v04/author；原initial三seed成本沿[D27 FIT_COSTS](../../seawave_seen_reference/run01/report01/FIT_COSTS.json)，不重训练或按本外部结果重新选epoch。
- 协调独立纯元数据：[D41_GEOMETRY](COORDINATOR_D41_GEOMETRY.json)，与上表全项一致。缓存content身份目前是旧receipt+现stat，尚未当场读取；实际数组/新推理必须待具体唯一执行决定及源码核对，0新下载/fit/目标校准。
