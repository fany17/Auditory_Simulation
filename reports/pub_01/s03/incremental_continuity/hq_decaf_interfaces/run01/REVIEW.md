# D34 完整结果执行复核

2026-12-02 · PUB-01-S03_SS07。结论：**技术与独立数值PASS_WITH_LIMITATIONS；性能增益未成立，科研goal继续ACTIVE。** 原准备阶段review保留为[INTERFACE_PREPARATION_REVIEW.md](INTERFACE_PREPARATION_REVIEW.md)。

## 技术与复现

唯一input_v05/PROTOCOL_V02（a765b234…）完成九个实际fit，174695更新；三HQ满1000轮，EEG三组8轮、FULL5/4/4轮，严格按先定选点/early-stop，没有重训/恢复/延长。9个STARTED/PREIMPORT和真实Popen.wait EXIT0完整；原supervisor3433090已退出。3037个完整epoch/337次部署验证保留。

全部15新seed规则、11280块/735人/75story/105642native窗口及9次TRAIN尺度具有完整轻量表。固定C/K六条引用另列，共21规则/1029人；没有把引用当本轮训练。物理主mask752/2887631点不变，所有新角色去warmup支持相同。全float32网络、float64原dtype统计与最终输出；无VAL真minmax/teacher输入、无按人/story尺度拟合。

协调已实际运行冻结缓存审计：99036检查、最大误差3.885780586e−16（门2e−10不放宽）、prior0缓存差0；SELECTED/CURRENT/Adam/选点/patience/源/输入stamp及完整成本核验通过，真实Popen.wait EXIT0。限于保存状态/目标/缓存：没有独立EEG→NN或forecaster重放、未重新拟合TRAIN仿射、未重评分全部未选epoch。执行者没有重复该审计。[独立审阅](COORDINATOR_RESULT_REVIEW.md)

白名单轻量包185成员/1503503B，CRC及184文件SHA全通过。42个参数/缓存只有服务器路径、字节与SHA，不包含PT/NPY/NPZ或可部署norm/a/b。所有旧失败/源/数据保留，没有服务器Git、新数据/权重下载或患者路径。

## 七图实际审阅与显示订正

执行者逐张实际查看01、02、03、04、05、06、07。图5 V01在角色之间颜色自动循环而图例固定，会误导读者，已保留原图，以唯一V02固定全图三指标颜色；V02也已实际查看。图1/2主表与配对seed方向一致；图3各panel纵轴不同、HQ每10轮采样在正文明确；图4人员/story混杂保留；图6worker-body不是纯GPU时长；图7不同角色loss不能横比。没有只从文件名推断图意，没有宣称已做浏览器渲染检查。

完整正文逐图解释主r/MSE、原始/干预、seed/person/story、native/去warmup、teacher与部署差异、训练轨迹及全部成本；21条seed原值/18配对seed差附表不截断，原全部epoch/逐人表可追溯。协调已实际通读正文/全部附表并逐张看七canonical图，完整图文PASS_WITH_LIMITATIONS；其自有记录独立保存，这不是执行者单方验收。

## 科学接受和父任务一致性

HQ/EEG/FULL三角色均低冻结C/K；FULL相对匹配EEG及同模型prior0，三seed和人均49/49 r均降。原历史虽优反转但不能单独证明有效历史。prior0 MSE沿用原FULL尺度，不能把该干预当另训并独立校准的EEG基线。全部比较仍是重复开发VAL/五story，不做新显著性、独立SOTA或ICML创新声明。

共享与个人、单与双专家、参数/训练/选点次数、target norm、local minmax、lag0/500ms、离线未来及代码/论文差异已入完整报告，不把阴性归到唯一teacher原因。D35个人HQ科学矩阵已审定，实现与最多4次真实TRAIN有界工程获授权，正式fit尚未启动；以[实际协调决定](COORDINATOR_NEXT_DECISION.md)为准。当前仅元数据可行性，无新fit/alpha网格/旧test/外部开门。

仍在SS07已有公开方法范围，patient FORBIDDEN、2203-only、轻量本地边界不变；不宣告SS07/父PUB-01完成，不自动启动新主节点或患者任务。
