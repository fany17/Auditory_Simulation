# D48 唯一决定：共享长窗E与旧共享T/W的固定两支持迁移

2026-12-04。D47完整独立数值、正文和三图通过，固定组合的相关性跨记录优势保留而MSE不保留。依据用户持续goal及已授权既有公开资产，现授权下列一个固定评价矩阵。D47精确提交和完整归档后直接实现；必要薄接口纯合成、一次实际源码/协议核对和结果前独立审计冻结后唯一执行，不重复用户许可、不停在metadata、不新增真实工程pilot。

## 问题与固定角色

检验**共享**长窗E输出与共享T/W组合在原ds004408和原Sparr留出人员支持上的适用性。它是另一个共享系统，不能称D45/D47个人模型的外部确认。原三个D44 `L_E_seed1024/2026/31415/SELECTED.pt`（选中epoch8/10/9，628131参数）为唯一E来源，不用个人权重、不做个人适配。精确来源见[实际元数据接口](SHARED_E_INTERFACE.md)。

两支持各自唯一七规则：T3、W3、E3、C6=(T3+W3)/2、ET6=(E3+T3)/2、EW6=(E3+W3)/2、ETW9=(E3+T3+W3)/3。各自完整14配对沿D46/D47（三新规则各对四控制，再ETW9对ET6/EW6）。主对照仍ET6−C6、ETW9−C6，全部双指标、人和目标组反例报告。两支持不pool、没有总排名汇总；不增加比例、K、head选择、ensemble公式、置信区间网格、bootstrap或LOFO，不按任何新成绩选seed/权重/人员。

ds004408原19人380条20clip均已在D15/D41评分，20clip来自既有叙述内容，不当20独立来源。Sparr原13人75条不在原TRAIN/VAL，但旧test_heldout已在D10/D42评分；9目标组实为8family。均明确 **POST-HOC EXPLORATORY / PREVIOUSLY EXPOSED**，不是新盲测或独立SOTA确认。

## 唯一输入与算子

- EXTERNAL只用D41协议 `8ee7700fc24ef4781f024017b8189af1a804c59dac897f62063fd3aeda1cb035` 原380行/760 waves+valid缓存；HELDOUT只用D42协议 `1ce42d209ec375b54df652b4a8a3827a0d6d4ccdb646fd4fbde94f158971189f` 原75行/150缓存。旧缓存共515620148B，目标只取第七列，不打开原target、音频、Mel或任何TRAIN/CAL/VAL/seen数组。
- 先两支持所有T3/W3/C6原6480块（2964+3516）以abs1e−12完整桥接并持久写成功门，再加载E权重/读取EEG执行新E。旧T/W均0新NN、0重新标定，原mask/有效块/坐标保持。
- 仅新增读取相应455条既有processed EEG。EXTERNAL已是64×N FP32，保留原128→64模板、坏道/CAR/HP/64Hz与整record无标签gain，不重新映射、滤波、估gain或借目标校正；原gain离线/transductive与物理增益/同步UNVERIFIED必须保留。HELDOUT按旧方向、common裁剪→FP32→原TRAIN channel norm，绝不套外部gain。
- E固定D44原EEG norm、target norm第0 envelope坐标及三个原TRAIN正仿射。每seed先逆target norm、再a,b一次、再物理mean3；无新统计/校准/目标可见适配。实际输入规范与D47相同算子，不调用会读取其他角色的完整Signals loader。
- 原1920点30秒从0无重叠完整瓦片、record内B8、真实[N−1920,N)尾输入只填未覆盖后缀；无padding假尾、预测Hann混合或跨record。eval/no_grad、FP32、TF32/AMP关闭。其他head随模型产生但不新增性能规则。

## 精确预算与保存

[已独立核元数据几何](COORDINATOR_SHARED_E_GEOMETRY.json)保持原历史标签，其计数由本决定正式采用；无需重做上游审计。

| 支持 | record/人/目标组 | 原块/评分点 | E model-record/1920窗/B8调用/输入点 | 七规则块/人/组 | 十四配对人/组 |
|---|---|---|---|---|---|
| EXTERNAL | 380/19/20 | 988/3793445 | 1140/7524/1140/14446080 | 6916/133/140 | 266/280 |
| HELDOUT | 75/13/9 | 1172/4500405 | 225/7386/972/14181120 | 8204/91/63 | 182/126 |

总1365 E model-record、14910窗、2112次B8、28627200输入点，含1365真实尾。0optimizer/fit/新尺度。每支持按块r/MSE→人内均→人等权宏；目标组也先各组人内均再人宏，不按record或块数给长记录/多记录人额外权重。

每支持只保存一个全record FP64 E3 NPZ及稳定原rows序号/record/subject/group/权重与统计身份manifest。payload分别35308536/37042856B，合72351392B，header实计；不重复保存旧T/W或三seed完整预测。全部科学数组/权重/规范/系数留2203，Windows只轻量。

建议独立根 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_shared_long_window_complement_20261204`，本地 `reports/pub_01/s03/incremental_continuity/shared_long_window_complement/run01`。单worker四CPU/一GPU4GiB/RSS8GiB、wall1200s、根512MiB、SATA至少64GiB；两支持顺序处理，同一源/矩阵先冻结，不根据第一支持改第二支持。保护界不是ETA；失败保留原件，不自动放宽重跑。

## 身份准入、必要合成与独立审计

910旧缓存按可信D41/D42 manifest SHA各核一次后stamp复用；3共享E权重+3affine+2norm按可信D44/D45 SHA各核一次后stamp复用。455EEG沿既有D41/D42可信输入身份/stamp，无须重复大文件全hash；任何schema/身份不一致在真实科学前明确修复版本并保留原件。绑定实际导入源、原评分表/manifest/规范与权重receipt，父子自身PID/UID/startticks/CPU/GPU、真实Popen.wait EXIT必须记录。

pure只覆盖新增双支持schema/完整record映射、EXTERNAL与HELDOUT不同raw转换、同人多record不等块数的组宏、原桥门先于E、两支持不pool和有限/非finite拒绝。已验证的模型、尾拼接与七公式数学直接复用，不重做真实工程/训练或完整旧审计。

协调结果前冻结：独立读取两E3/旧waves/valid并用独立公式重算所有14规则行、28配对及各人/目标组、原6480桥和完整来源/预算。有限NN只预定各支持原rows[0]：EXTERNAL `sub-001_task-listening_run-01_eeg`前5完整瓦片9600点；HELDOUT `sub-072_ses-varyingStories09_task-listeningActive_run-06_eeg.bdf.gz`前8瓦片15360点；各3seed一次batch，共6调用39窗。评分abs1e−12；E3点检atol1e−5+rtol1e−5，finite先验，不因结果改门。0新fit/校准，不重放455记录；有限NN不称全EEG独立复现。实际完整结果后一次审计，生产/继承/独立审计成本分账。

实际源/冻结一次核对通过即执行。完整图文与归档后精确commit/push现分支；D47及此前源/结果保持。不得因MSE或r阴性加尺度/比例搜索。患者/STN、新数据下载、服务器Git、原CNN/TRF/stash、自动合并PR及未授权下游保持关闭。goal ACTIVE，当前D48正式推理尚未开始。
