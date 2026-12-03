# D38 固定专家内部表征联合读出执行记录

PUB-01-S03_SS07内部下一步，patient data FORBIDDEN、全部数据/模型/计算2203；本地仅代码、配置、路径/身份与轻量证据。科学决定见COORDINATOR_DECISION.md，属于已授权四角色矩阵；正式仍需绑定实际源码的一次执行审阅，不等待重复人类许可。

## 固定矩阵和部署边界

只用D33 HELD85 CAL/49人/三seed原个人T/W和原fold0统计、Ccap，保持原1153×3840段/4427520点。T取encoder.output之前64维token，原192/hop96/global64/Hann逐通道FP64累加；W取final_conv[2]之前32维GELU，原4096/halo124裁切。完整T/W/C在同次forward保留并逐点核旧HELD缓存，固定atol/rtol均1e−12，原mask不变。全部网络eval/no_grad，hook不替代输出、不改参数或RNG，结束立即remove。

P2原物理[T,W]输出控制、T64、W32、TW96四个共享人等权线性残差角色，响应y−C，部署C+修正。另C和TRAIN残差均值各三seed，共18规则。每个实际TRAIN列统计/常量列/响应均值重算；不使用全人CAL或旧norm。四角色各自按三seed等权inner物理人宏r选同一λ，严格tie低MSE/大λ；原九λ不扩。六唯一inner集合×三seed×四角色=72分解/648向量，全部16个outer-role选择冻结后才四outer48分解/48向量，共120/696；outer不跑全λ表。

全373572 inner段/19008人/432seed候选及144shared候选，outer20754段/882人/72family和全部15个TW配对（C/均值/P/T/W×3seed）保留。共同物理坐标不等于64/32/96容量匹配，也不等于不同个人潜坐标语义一致；不移植系数到FULL，不读旧VAL/test/IS/外部。任何阳性仍为HELD条件内部探索，必须另过同helper输出控制/组件与最终FULL C/K更高门。

## 一次提取、资源及服务器证据

正式一次255T+255W模型记录：T2478 calls/158592输入192窗/143241保留窗，W3480 calls/14587656输入sample-times。三seed原段96维FP64在RAM保留10,201,006,080B，角色逐段取列/子矩复用，不写全特征或native token。255份record×seed原始98列充分矩复用正式同次XTX，12个预定四family首record首段×三seed特征/对应原标量保存，供独立有限审计；不额外NN或全特征遍历。全部模型/统计/OOF在2203。

12列OOF修正净425,041,920B、raw读出系数275,616B；完整CSV512B行上界、充分矩、预定feature和128MiB封存/元数据余量合计forecast831,125,984B，低于1GiB根上限。正式单进程导入前4CPU、GPU8GiB reserved/RSS32GiB/2h、SATA保留64GiB为保护界非ETA；原始数据/权重均不复制到新根。保留实际Popen.wait、身份和异常退出，不自动恢复/重试。

## 已完成工程与原失败

独立根`/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_internal_representation_readout_20261203`。input_v01仅保存工程协议，无NN。协调补准入身份后V02对294唯一CURRENT实际SHA逐一核原receipt，并显式绑定实际import代码/config及三fold FT/READOUT/UPSTREAM；V03以后绑定该核验协议、复核stamp/receipt复用，不重复多次hash6.3GB。

V02工程进程3541397真实EXIT1：发生在纯synthetic、专家/EEG加载前，0真实调用。原因是NumPy float64 scalar×float32 vector的旧逐点参考仍为float32，误差1.06097e−4；正式Hann累加已FP64。原源/协议/失败/退出保留。0NN诊断显式把参考向量转FP64后差0，物理仿射误差1.13687e−13，原2e−12门未放宽；只修参考及版本标签。

V03协议4075d621…下唯一四次真实无梯度工程完成：worker3542086/UID1012/ticks152757275，真实Popen.wait EXIT0。T[64,192,64] plain/hook各一次、W[1,64,4344] plain/hook各一次；两者输出逐位相等。另原T64→8与W32→1小层各一次单列且逐位复原，非额外整专家forward。状态/RNG/eval不变、hook移除，1 EEG/0target/0optimizer/0性能评价。wall1.064382秒/CPU1.186480秒、外层3.077563秒，RSS1388331008B/CUDAreserved236978176B；原synthetic Hann误差0、四role子矩8.88e−16。工程模型未保存为训练起点。

工程后只有一轮纯四role×九λ、非等人员加权增广LS参考：36 mock向量coef差1.40860e−15、TRAIN矩差6.24500e−17，0真实数组/NN/fit。不是新增真实pilot，不重复工程。

## 正式冻结状态

input_v04五源、PROTOCOL_V01 SHA `e509e73a108f2226e21d6530140ab19379aeb60951e6d7f5c538e033b5784aad`；52源/小资产、264输入stamp、294原权重身份。T/W core与真实V03工程提取算子相同；formal run另有W32和完整98列finite护栏。白名单44准备文件/原失败/各版自有源码ZIP已本地逐SHA/CRC核验，当前五源与服务器实际字节相同。无参数/数组载荷回传。

以下句子保留为历史准备状态：当时正式尚未启动，待协调实际字节/预算核对后写EXECUTION_REVIEW，再以原input_v04唯一launch；实际已执行并结束，见下节完整终态。完成后只在真实COMPLETED+EXIT0下读全表/解释结果，独立数值审计由协调负责；不把工程PASS当性能成功。goal保持ACTIVE，D37封存不重跑。

## 完整终态

原唯一正式进程已真实EXIT0/监督通过；120分解696向量、全部18规则/1153段/49人完成。wall220.045115秒/CPU648.294356秒、RSS12307484672B；255条原T/W/C标量桥最大差0。TW均r .225974329890低于C .228002553475及P/W，候选NO_GO。预定独立审计1652534检查通过，有有限T6encoder/W4 NN点检，非0NN或全量重放。完整范围与继承成本见REPORT/REVIEW。当前收束图文/归档；后续D39仅固定公式读取既有缓存另按协调决定执行，不扩D38。
