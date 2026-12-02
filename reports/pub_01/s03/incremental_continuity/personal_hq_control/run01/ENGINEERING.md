# D35 有界工程实测

工程使用冻结 input_v01，协议 SHA `a6db35b19630219dc125c5c35f340ffd92fe86453a8f3777c60d316ec48db360`，16 源/小资产和 530 既有 stamp。仅 seed1024/sub-001 的四个既有 TRAIN 步，非连续且全部丢弃，绝不作为正式初始化。原回执见 [COMPLETED](engineering_v01/COMPLETED.json)、[真实 EXIT](ENGINEERING_EXIT.json)、[监督器 EXIT](ENGINEERING_SUPERVISOR_EXIT.json)。未读取 VAL 数组、旧 test 或外部数据。

实际 worker3452472/UID1012/startticks148497009，真实 Popen.wait=0；外层6.050560秒，worker wall4.510543秒/CPU3.263204秒。四步 source index0/1197/1196/9288，各自输入2/5/3/2个320窗，监督8/8/8/1窗；包含跨记录、尾输入与最后不足B8批。共4次优化、25个512窗、12,738有效目标呈现、12个320输入窗/3,840输入点。11,094,273参数均有有限梯度。

独立逐点合成参照覆盖 mask、可微拼接、跨记录与真实尾，输出最大差4.44e−16，梯度最大差1.39e−15，低于预定2e−12/2e−10门；改变无效目标不改变目标值。合成本身0真实专家 NN/optimizer/数组。另一次B64零输入评价仅检查最大验证形状内存，不是 VAL 性能 pilot。没有追加真实优化更新。

CURRENT 原子写入133,392,585 B，模型示例44,426,995 B；保存后加载的网络/Adam/scheduler/RNG值相等。此检查不证明下一步恢复轨迹一致，本轮禁止 resume。CUDA峰 allocated447,263,232 B/reserved815,792,128 B，RSS峰1,902,866,432 B。三条实际源 EEG/target 均 float64。后3步实测约.0697/.0319/.0412秒，包含不同输入形状/记录载入，不能据此承诺完整147项ETA或8倍吞吐。

工程原源保存在 [engineering_source_v01](engineering_source_v01/)；正式新增 driver/train 只补入真实队列、−1复核、早停/身份/账本和资源保护，不重做四步。最终 epoch 游标使用最后实际执行的 epoch 与末step，避免早停把 CURRENT 误记到未执行的下一轮。正式静态检查确认四源可解析、fit/launch/supervise 的 --resume 在科学导入前拒绝；0新NN/optimizer。

工程技术结果通过。协调已独立读取原回执并核对几何与状态大小；正式执行仍以对应冻结协议的实际执行审阅为准。本工程不产生科研性能结果，不证明个人适配收益或 SOTA。
