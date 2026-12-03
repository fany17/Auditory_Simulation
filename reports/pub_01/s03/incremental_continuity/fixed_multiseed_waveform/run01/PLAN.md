# D39 固定三seed波形平均执行记录

PUB-01-S03_SS07内部有界检查；patient FORBIDDEN，所有缓存读取/评分2203。D38已完成全文/五图独立审阅、精确提交与完整zongjie封存后，才接本轮。依据D38run01/COORDINATOR_NEXT_DECISION：只开放D33 HELD CAL和D30 FULL旧VAL既有六专家波形、目标列和原mask，未开放原EEG/envelope、IS、test、DTU、ds004408或新数据。

## 唯一公式与支持

seed顺序1024/2026/31415，原七列顺序三T列、三W列、target。新增且只新增三个采样点固定等权公式：T3=三T波形均值，W3=三W波形均值，C6=六专家波形均值；不按人/story/块/结果挑权重或seed。原C_s=(T_s+W_s)/2三条同时复算为恒等控制，每份支持六规则。波形先平均再评分，不是三seed r平均；C6是一个六专家系统，不能制造三个seed复现或seed标准误。

CAL原85 records/49人/四family，1153完整3840段、4,427,520点；FULL原49 records/49人/五story，752块、2,887,631原positive-Hann有效点。两支持分开报告，绝不拼接样本。原C全部5715块先通过固定abs/rel1e−12身份门并落ORIGINAL_C_BRIDGE，才统一评分三个新公式。所有输入有限，真正常量r0加退化标志，非finite拒绝；掩码先应用、原块范围/有效点数不变。

先人内全部段平均再49人宏，family/story内也先汇人再组宏，完整11430段行、588人、54组、12规则。三新系统对三C九项比较，加C6对T3/W3两项，两支持共22摘要/1078人配对。逐组去掉后从段重新汇人，54 LOFO宏/99配对，记录缺失人名单和实际剩余人数；不平均组宏替代人宏。原三C分数均值单列为参考而不称C6。FULL仅引用D33已发布三个K标量，不读参数、不生成K6。

## 读取、资源和冻结

只268份旧waves/mask，429,301,133B；缓存目标列与波形同一文件，无额外原target读取。prepare只解析现成JSON/CSV及stat，不读取数组/真实性能pilot。正式每文件核原SHA一次、只读mmap复用，先原C gate、后新公式，不保存任何时域预测数组或复制原缓存。

单进程4CPU、GPU不可见、RSS2GiB、wall120秒、根64MiB、SATA保留64GiB。fresh-only，不resume/自动重试。父持实际Popen.wait，正常和异常路径均留真实EXIT/PID/UID/startticks；子进程在NumPy导入前绑定CPU/GPU空并核父注册身份。

根`/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_multiseed_waveform_20261203`，input_v01三源，PROTOCOL_V01 SHA `022eb52c7fdd325d4eaf2c40e562b9352848d64e7679a2abe0c37901d7ee1d16`。原C评分CSV、CAL固定来源/seed列次序和FULL显式列清单、原矩阵坐标与268路径/SHA/stamp均冻结。缓存/参数不回传，Windows只轻量代码/结构化标量/静态图文。

纯合成实际SSH exit0/PASS：平均波形r1.0000000000000002、平均两原分数.411795150435，固定C6=三C波形均值最大差1.11e−16；mask/不齐块与人宏、真常量/非有限反例通过。0真实缓存/NN/fit。三源AST及本地与实际冻结源SHA相同，原协议SHA核验通过。以上准备期状态为历史：当时尚未启动，待实际审阅后唯一launch；现已完整真实EXIT0，见终态。

## 判读与交付

T3/W3各三专家、C6六专家，原C每条两专家；披露不同推理/继承成本，不能称同算力架构胜利或普通ensemble创新/SOTA。CAL及FULL旧VAL均反复开发暴露，FULL原个人权重也用此VAL选点；不因本轮分数较高再调组合、删人/组或扩模型。当前没有新性能结论，goal ACTIVE。完成真实退出后完整报告r/MSE/全人/组、全部固定规则和阴性，独立审计由协调负责。

## 实际终态

原唯一worker3548635/UID1012/ticks152996745真实Popen.wait EXIT0/监督通过；全部268缓存和5715原C门先通过，后完成12规则/11430块/588人/全十表。C6 FULL r.239610235008、CAL .235970041146，人宏相关分别高于原C分数均值.231533661038/.228002553475。MSE非全部优、C6只有一个六专家系统，不是三seed重复；0NN/fit/原EEG或目标数组。独立全缓存审计177769检查通过，完整范围见REPORT/REVIEW，不能称原EEG→NN重放。当前收束提交/归档，后仅查既有外部轻量历史元数据，不读外部信号/新评分。
