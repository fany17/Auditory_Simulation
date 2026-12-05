# HQ / DECAF 接口准备复核

2026-12-02，PUB-01-S03_SS07。结论：**PASS_WITH_LIMITATIONS，仅源码/元数据准备，不是训练或方法等价验收**。

- 技术：2203实际执行stdlib-only接口脚本，426/49记录、70/49人、71维编号、条件窗口/调度计数与协调独立JSON核算相同。密集瓦片覆盖全部752块，DECAF原生缺口1,447,119点，与协调从D33缓存mask独立重建相等。14种密集坐标合成案例及原生/位移边界检查通过，无作者导入/NN/fit。
- 参数：逐构造式静态核算声明/输出活跃数，分别列关闭conditioner与forecaster未使用输出的模块，未冒称测过真实autograd。官方与DECAF同seed构造顺序不同，需未来同起点工程验证。
- 接口：TRAIN teacher仅允许TRAIN target；VAL历史来自过去EEG预测。原作者teacher VAL与双sigmoid不得接入部署选点。两个作者main自动test均禁用。过去原sigmoid缓存和当前minmax输出分开，避免误把融合输出反馈或归一化两次。
- 统计：当前没有读取信号/拟合统计。HQ TRAIN mean/std与统一正仿射尺度均为候选适配，不能假定原挑战已处理资产与本数据等价。VAL目标仅评分，无逆尺度/teacher输入。
- 预算：HQ1000轮是6000更新/seed；首选总272100更新为上限，不是完成数。模型状态约3.406GiB上界，新root8GiB候选。16GiB初始GPU候选未测量，正文改推荐32GiB并标尚待工程；不覆盖初始元数据回执。
- 科学范围：同协议开发比较，不复现作者原split/数据/500ms；DECAF matched EEG-only与full才是历史模块主要归因，HQ是另一强参照。HQ固定1000轮与DECAF部署VAL选点策略不同，须与完整成本同报。全部结果仍重复开发VAL，非SOTA确认。
- 父任务：SS07内部已有公开方法准备，不改变PUB-01 question、patient FORBIDDEN、仅2203计算、旧test/外部冻结，不新建旁支。

当前检查覆盖实际修改的元数据坐标/计数与关键科学接口。没有独立真实NN数值验收；协调将在具体决定前审读本稿，正式模型实现后才验证前向/梯度/资源。不得将这份准备review替代该验收。
