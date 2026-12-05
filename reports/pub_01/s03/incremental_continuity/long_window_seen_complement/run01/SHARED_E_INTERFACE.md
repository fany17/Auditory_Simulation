# 既有共享T/W缓存接共享E：仅元数据接口事实

2026-12-04，D47之后条件准备，0数组/0NN/0fit/0新目标处理；尚未授权旧heldout或ds004408的数值读取/评价。不是个人E的外部确认。以下仅已存JSON/源码事实，完整几何沿协调COORDINATOR_SHARED_E_GEOMETRY，不重复上游审计或统计计数。

共享E唯一来源：D44六fit中的三个 `L_E_seed{seed}/SELECTED.pt`，路径根 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_joint_acoustics_20261203/fits`。628131参数、原426TRAIN训练/49VAL选点，与D45 147个人selected不同；无subject条件器或19/13人个人checkpoint映射。原三个正仿射为相同目录 `AFFINE.npz`，仅原TRAIN拟合，不能用新目标重拟或二次施加。

| seed | 旧selected epoch | 共享weight SHA256 | 原TRAIN AFFINE SHA256 |
| --- | --- | --- | --- |
| 1024 | 8 | `7132e4a86da6f4a30fd20193c0dacb041ef8e2f9429500a3cdbfd22d31d5fb8a` | `e3843519a25189d45d557f03d0648a8d5e027d02f212c967a0c69c6eddb77a4d` |
| 2026 | 10 | `3d9c7492772511091d2d3308399d51aa9e97ff981d51f5ceb189c2429dcbeb12` | `613049a51a015128d229b9e68451073c7872da49a1217d3fb33a1960135d18fa` |
| 31415 | 9 | `9dd15bf94297ecd64057d408fecd81f1395fb593c3c50bd39927f9f26938c122` | `9945db514250b2448f56c7d9407802156ae20b32c69093d0f6048662c314f105` |

规范：EEG `/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz` SHA `2ed88be6c5d2279a65276e20d20fc3725d2d7e21185a90452886b367759784d8`，与两个旧T/W协议的sources逐字一致。target norm为D44根 `TRAIN_TARGET_NORM.npz` SHA `fe09c3180c156dbc7c19f08c9128b18c5db8a81cad311ca4717804be90e56085`，只用第0 envelope坐标、TRAIN count24107520。共享selected/affine/norm的旧可信路径/SHA/stamp来自D45 PROTOCOL.inherit/norms，不解码任何新tensor。

| 支持 | 旧输入与现成物理缓存身份 | 必须保持的输入路径及暴露 | 现成几何（未执行） |
| --- | --- | --- | --- |
| ds004408 | D41 PROTOCOL_V02 SHA `8ee7700fc24ef4781f024017b8189af1a804c59dac897f62063fd3aeda1cb035`；其CACHE_MANIFEST固定七列T3seed/W3seed/target，760 waves+valid有旧SHA；380行record/person/length顺序同原rows，processed EEG有原400项身份核验与input_sha256/stamp | 原 `/home/fanyu/auditory_simulation_m6a/pub_01/s03_openneuro_confirmation_20261102/processed_EEG/`，已是64×N FP32；保留旧128→64模板/坏道/CAR/.5HzHP/64Hz、原整record无标签gain和lag0，不重新空间映射/估gain/滤波。先raw转FP32再原TRAIN norm转FP32。全19人380条已在旧D15/D41评分，不是新盲测；gain离线/transductive、物理增益/同步UNVERIFIED | 1140 E model-record/7524真实1920窗/1140 B8/14446080点；988原块3793445有效点；单E3 FP64 payload35308536B（header另计） |
| Sparr heldout | D42 PROTOCOL_V02 SHA `1ce42d209ec375b54df652b4a8a3827a0d6d4ccdb646fd4fbde94f158971189f`；其CACHE_MANIFEST固定七列、150容器有旧SHA；75行record/person/common长度同原rows及input_headers/stamp | 原 `/home/fanyu/auditory_simulation_m6a/pub_01/s06/sparrkulee_v3.1/raw/derivatives/preprocessed_eeg/`，已处理64Hz，二维方向按旧contract，先裁common再FP32再原TRAIN norm；不套ds的gain/通道映射。13人不在原TRAIN/VAL，但旧test_heldout已在D10/D42评分，不能重新称未看test | 225 E model-record/7386真实1920窗/972 B8/14181120点；1172原块4500405有效点；E3payload37042856B（header另计） |

可执行薄接口在代码层成立：复用D44 `long_window_data.deploy` 原30s1920从0无重叠/B8、真实末输入只补后缀，eval/no_grad/FP32、TF32/AMP关闭；每seed先逆固定TRAIN env norm，再旧a,b一次，再物理mean3。共享E不需要T的原192/96跨record phase；旧T/W保持已生成全物理缓存与原valid，不重新前向。目标若后续获准，只从缓存第7列取，不重读原target/Mel/音频。已有两个支持的全部JSON record/person/length及规范SHA对应已核，未证明当前载荷数值或性能（没有打开数组）。

两个支持各自固定七规则/十四配对、先桥旧T3/W3/C6，再唯一E推理；不pool人群或跨支持共享选点，不据外部r/MSE新调norm/a,b/比例。具体执行和预算保护/有限审计仍待协调唯一决定。该路径检验的是另一个共享系统的跨人/跨数据域适用性，不确认D45/D47个人系统泛化；外部旧gain、target包络处理/幅值域、旧暴露和原VAL设计选择均限制结论。两支持不需要新训练、数据下载或T/W NN，也不能因0新fit称部署免费/创新/SOTA。

源索引：[D41原报告](../../shared_c6_external/run01/REPORT.md)、[D42原报告](../../shared_c6_heldout/run01/REPORT.md)、[D45继承清单](../../personal_long_window/run01/PROTOCOL_V01.json)、[D44模型/规范报告](../../long_window_joint_acoustics/run01/REPORT.md)。只核既有轻量来源，当前旧支持的科学数值仍关闭。
