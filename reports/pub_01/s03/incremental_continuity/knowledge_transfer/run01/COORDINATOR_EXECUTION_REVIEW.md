# D49 实际执行审阅：通过，保留科学限制

2026-12-04。已逐段读取实际五入口，核对教师/学生的实际缓存 schema、原 gold 样例、运行保护、原始 D44 模型/数据路径和固定矩阵。仅授权[原唯一决定](../../shared_long_window_complement/run01/COORDINATOR_NEXT_DECISION.md)所列执行，未产生新的真实工程更新或新试验分支。

## 实际绑定

- [协议](PROTOCOL_V01.json)：`1466c5512aa4cf58036b87b0d73a2065e93d282347c90bb391fa6a8f4161b8b3`。
- [完整绑定](FORMAL_BINDING.json)：`72f429d165645220708f6542bfaa01ec3bdfff2f40b09b9a7f5a28dfe276aa75`。
- [执行回执](EXECUTION_REVIEW.json)与[结果前审计冻结](coordinator_audit_v01/FROZEN.json)：后者 SHA `10dfdb9529c19ad9bcc3b0a4da1c1b5c55a36c13e07ca2b90c8a4436c040cf8c`。
- 实际冻结 88 个源/小资产、30 个 payload 逐 SHA 一次、521 个原 TRAIN/VAL 文件 stamp。读取历史归一化，不重新拟合；源与共同 worktree 逐字节相同。

## 科学与实现

教师原 T TRAIN 顺序与学生不同，按 record 键保留原 phase offset；T 的前四窗 calibrated-P 回退及192/96 Hann均保留。E 原物理 TRAIN 输出只应用旧正仿射一次。W 原 CORE4096/halo124、FP32及 cuDNN TF32权限沿原实现。全部7520既有VAL gold块先通过固定1e-12门，才允许唯一W TRAIN推理。q=(T3+W3+E3)/3；无效坐标置有限0且mask=false，损失先选点再运算。

学生 G/D 均使用原 L_E 628131 参数随机初始化、原475缓存、排列/随机流、60轮与选点/调度。两者共享mask，G不加载q数值；D采用固定真y/q等权MSE。每轮47396664辅助点呈现，总1110960更新；原PCC-only E按相同源/初值/顺序复用。双bank、CURRENT引用与真实Popen退出链已读。六次selected TRAIN OLS及全预测保存属于既定额外成本。

## 独立纯合成

[实际回执](COORDINATOR_OBJECTIVE_SYNTHETIC.json)及[真实退出](COORDINATOR_OBJECTIVE_SYNTHETIC_EXIT.json)：PID3696368/UID1012/startticks160714447，Popen.wait EXIT0，外层1.365957秒。24组B6/B8 × 两角色 × 常量/非恒定/单有效点/排除NaN覆盖，8622检查与2个坏mask预期拒绝。独立解析PCC/MSE梯度比实际Torch autograd，普通点另作有限差分：loss最大差2.22044604925031e-16、梯度8.5265128291212e-14、差分1.00335307770538e-10，预设门未放宽。0真实科学数组/模型NN/optimizer。

审计仅stdlib prepare PID3696657/UID1012/startticks160737336，真实EXIT0/0.164002秒。全q有限/mask/计数、全已存评分/状态/六TRAIN OLS和全部固定参考将在完整退出后独立复核；NN仅两TRAIN CORE×三Wseed和一VAL首B8×六selected学生，共6W+6学生calls。全部坐标与源已在结果前冻结，不冒称全EEG重放。

## 资源和结论边界

实际持久+两并发原子峰forecast3576180754字节，准入要求SATA64GiB保留加forecast，4GiB只是新根上限。两worker各4CPU、CUDA12GiB/RSS8GiB，教师CUDA4GiB；teacher2h/fit24h/queue96h为保护上限而非ETA。所有科学载荷留2203。

教师是拟合内TRAIN输出，可能使用学生crop外上下文；不是OOF、在线因果或可无损压缩保证。只有D相对G的完整比较才回答教师信息的增益。开发VAL已反复暴露，全部结果POST-HOC INTERNAL EXPLORATORY；普通蒸馏/集成不能凭技术通过称创新或SOTA。goal保持ACTIVE。
