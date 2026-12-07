# D30：固定等权互补诊断

所属 `PUB-01-S03_SS07`，延续同一公开 EEG 性能问题。患者资料 FORBIDDEN，SS07 ACTIVE。D29 已完整交付；本轮不修改 D27/D29 冻结资料，不开旧 test/外部集，不下载、不训练、不重新选点。

## 冻结问题与唯一矩阵

依据 [协调决定](../../personal_transformer_control/run01/COORDINATOR_NEXT_DECISION.md)，检查个人 Transformer 与个人 Sea-Wave 的残差互补能否带来超过同架构双 seed 控制的开发性能。每人固定使用原来已经选中的六个模型。seed 顺序 1024→2026→31415→1024，next 为循环下一项。

| 规则 | 三个固定输出 |
|---|---|
| C_s | 0.5 T_s + 0.5 W_s |
| TT_s | 0.5 T_s + 0.5 T_next(s) |
| WW_s | 0.5 W_s + 0.5 W_next(s) |

共9条，不新增缩放/偏置/时移/校准，不按人、故事、seed 或块选择规则。先混合物理时间点预测，再在原有效支持计算 r/MSE。每条规则原752块→每人块均值→固定49人均值。主要比较 C 对 TT 和 WW，亦保留六个单模型参考。三个组合复用模型，不能当作独立训练重复；重复开发 VAL 不提供独立确认。

## 真实入口与预算

唯一源 [pub_01_s03_ss07_fixed_fusion.py](../../../../../../scripts/pub_01_s03_ss07_fixed_fusion.py)，服务器对应 `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_fusion_diagnostic_20261130.py`。新输出根同名但去掉 `.py`。[协议](PROTOCOL_V01.json) SHA `8ba37e1dc6860289d604201d90dd06a972634adef7c1cb16f1058b46eb304e7e`，源 SHA `a0232440610805f2954b19cb536907781b3ea30a22a3ca05ff001af263cc08bd`；freeze 仅 stdlib，0 NN/fit，绑定全部294份选中权重和原始来源。

每个模型只预测一次完整个人记录：T147模型记录/100524个实际native窗（91500保留）/1572调用；W147模型记录/2256调用/9328167输入样本时间。几何计数由实际 N/offset/global64 及 core4096/halo124 独立核算。总4512个原单模型评分块，同次前向沿原1e−4门复核；混合6768块，0optimizer。失败保留，不改门或悄悄重跑。

T 保持原 FP32 参数与全时域网络、global64槽位/padding、native192/hop96、FP64固定 Ccap/Hann、前四窗回退；W 保持原作者网络、CORE4096/halo124、weight_norm 与 FP32。matmul TF32=False、cuDNN TF32=True。加载 Parameter 原地 strict state_dict，不改为普通 Tensor functional 派发。

一张空闲 L40，4CPU 核在启动科学 Python 前绑定并继承到所有线程；CUDA reserved≤8GiB、RSS≤16GiB、root≤2GiB、cache≤256MiB、SATA保留64GiB、wall≤1800秒。stdlib supervisor 持久记录实际 PID/UID/startticks/affinity，Popen.wait 返回真实退出码；不自动恢复或重试。

## 缓存与独立核验接口

仅2203的 `cache/sub-XXX_waves.npy`：C-order float64 `[N,7]`，列固定 `[T1024,T2026,T31415,W1024,W2026,W31415,target]`；`sub-XXX_valid.npy`：bool `[N]`，定义为原native Hann权重和>1e−8。目标采用原envelope数值转换float64，不采用训练float32目标。49人 N总计2935045，98个NPY预计167310109字节；每人JSON包含record、原块start/stop/eligible/samples、六模型SHA/选中epoch、输入stamp，整体仍低于256MiB。未定义端点不外推；原mask的eligible独立保留。

保存 CACHE_MANIFEST/INFERENCE_COSTS、SINGLE_BLOCKS、MIXED_BLOCKS、PEOPLE、RULES、STORIES 和实际成本/退出凭据。缓存不回传Windows，仅轻量表与元数据回传。协调通过相同缓存独立NumPy复算全部九规则，0额外NN。

每块记录未中心化残差交叉矩 E[eA eB]、中心化残差相关、预测相关、均值/方差/协方差及混合r/MSE；检查 MSE=¼(MSE_A+MSE_B+2E[eAeB]) 与基于协方差的Pearson，原容差1e−10。固定合成数组仅检查算术，0真实NN。

## 交付与结论边界

技术检查输出schema、原单模型复现、精确调用/缓存预算、混合恒等式与真实退出；协调至少一次独立复核。Acceptance 单独报告性能相对强控制结果，不能用技术PASS代替。Parent consistency 保持公开资料/任务范围。

固定融合是常见集成诊断，不是新颖连续机制或SOTA确认；需披露双模型成本、T/W参数与时间权限、全部继承训练和seen-person开发暴露。C仅在完整均值及全部三个固定组合均超过WW和单W时成为后续性能候选；否则封存，不追加α网格或挑人。后续实验另由协调依据全结果具体决定，SS07不因单轮阴性而完成。
