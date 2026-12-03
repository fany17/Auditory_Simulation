# 唯一后续接口：长窗既有64Hz预处理EEG与联合声学监督（仅元数据）

2026-12-03。2203只读旧JSON/CSV、源码及46个NPZ的stat，**0音频/EEG/目标数组打开、0Mel生成、0NN/fit/校准、0新下载**。源码 [long_window_audio_metadata](../../../../../../scripts/pub_01_s03_ss07_long_window_audio_metadata.py)，实际机器预算 [LONG_WINDOW_AUDIO_GEOMETRY.json](LONG_WINDOW_AUDIO_GEOMETRY.json)，server `/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_audio_metadata_20261203/INTERFACE_GEOMETRY.json`。D43封存不改，以下仅一个两角色候选接口，不是正式结构或训练授权。

## 原资产和合法坐标

原D27 INVENTORY（SHA9f9ccde5…）中的426TRAIN/70人、49VAL/49人恰覆盖46个唯一story/audio_path：TRAIN41、VAL5。全部原48kHz单声道FP32 NPZ仍存在，总实物7,944,168,560B（波形标量载荷7,944,145,192B），没有使用同名noise_/t_触发辅助文件。既有2026-09-20 raw_stimulus_roles清单46项均PUBLISHED_STIMULUS_AUDIO/PASS/EXACT，已实际与publisher stimulus_data波形精确比较；本轮只复用该历史CSV及stat，不重新解码来冒称新数值检查。

匹配的2026-09-19 stimulus_provenance_v2覆盖每个story：原触发fs48000、first_trigger_s=0、原样本数与NPZ历史值一致；publisher envelope为64Hz、与data_dict envelope完全一致，路径与每条TRAIN/VAL一致。原data_dict的stimulus_sr已被envelope处理覆盖成64，**不能把它当原音频fs**。现有audio_path是expanded_archives/<story>.npz，键audio/fs来自历史format_qc，不是XLSR embedding。逐record、逐source、原字节/mtime、QC和来源CSV SHA均在机器预算中，未下载载荷。

沿原零点、lag0：EEG/envelope索引j对应音频时间j/64秒，按原common_samples N只取[0,N)，offset_samples=0、time_scale=1。此为已用publisher消费坐标，硬件物理同步仍UNKNOWN；不以trigger零点或元数据齐全证明实际播放同步。旧D27/D29 phase_offset/offset是192窗串接游标，不能拿来平移音频或30秒新窗口。

输入是当前已验证的64Hz预处理EEG，不是重新读取native raw EEG；既有envelope与split保持。不能为符合论文重滤30Hz、重算envelope、逐record标准化目标或换论文263/207/192 split；那会变成另一个问题。新Mel若生成，也按唯一story建立，再由record映射同一source前N点，不重新按人提取。

## 一个明确可实现但尚未执行的Mel网格

[SHINE v2 §4.2](https://arxiv.org/html/2602.23960v2#S4.SS2)说明25ms Hann、128Hz名义帧率、功率谱、十个Slaney归一化0–5kHz Mel、不取log并重采样64Hz。文章未完全给出FFT长度、center/pad、Hann端点与重采样器，不能只凭这些名称声称数值等价。

本稿唯一条件方案使用原48k：win_length=n_fft=1200、periodic Hann、hop375（精确128Hz），center=True/两端零pad600，power=2，Slaney频率映射且norm=Slaney，fmin0/fmax5000、10带、no-log；用固定polyphase1/2将128→64Hz，保留t=0相位，最后裁到每条原N。FFT没有额外零填充；这些是待协调冻结的显式适配，不是已证明的作者默认。不能用旧HDPS的16k/100Hz/log Mel cache替代。

仅按整数几何：每story原L点得到M128=1+floor(L/375)，M64=ceil(M128/2)；全部46个M64均≥其所用record最大N，因此**按这个条件方案无需因Mel再缩短任何原common N**。唯一FP32[time,10]预计105,922,880B；按475record复制会1,089,286,840B，应共享story缓存。后续真提取仍需固定滤波器窗/边界和验证实际shape/finite/端点时标，当前不做预处理或数值pilot。

## 30秒训练与部署的精确几何

| 项目 | TRAIN | VAL |
|---|---:|---:|
| 原record/人 | 426/70 | 49/49 |
| 原共同64Hz点 | 24,297,126 | 2,935,045 |
| 窗长/步幅 | 1920/960 | 1920/1920 |
| 完整窗/每pass | 24,686 | 1,511 |
| 模型输入采样时刻/每pass | 47,397,120 | 2,901,120 |
| 覆盖唯一record点 | 24,107,520 | 2,901,120 |
| 不入完整窗的record尾 | 189,606 | 33,925 |
| B8全局训练更新/尾 | 3,086/6 | 不适用 |
| 按record本地B8部署调用 | 不作训练步数 | 203 |

原752个3840点主评分块全部位于各record的完整30s前缀内，因此保留原Hann正支持2,887,631点，删减评分点0；尾33,925原点本来不入这752块，不需要用新padding改变主评分。部署只完整1920窗、无重叠/无Hann预测混合，按原坐标拼接，保留同752块先块后人49宏r/MSE。另可报告论文原生30s评分但不能替代物理60s主指标。TRAIN尾按此新完整长窗截断，比D43 dense512的972点不同，属于需披露的新监督预算，不静默叫相同训练方式。

如果未来协调选论文60epoch/B8、两个角色×三seed，条件算术为1,110,960更新、8,886,960长窗、每EEG与envelope各17,062,963,200输入/目标点呈现；joint三seed十Mel额外85,314,816,000标量目标呈现。60次VAL/fit共73,080 record-B8 calls/543,960窗/1,044,403,200输入点，不含另加起点或部署干预。**60轮、选点和结构当前未冻结，这不是启动许可或ETA**。不能用W小网络14ms/步推断新attention架构运行时间。

## 两角色的同协议约束与未决项

唯一候选为30s envelope-only及joint-envelope+十Mel，两者必须同EEG backbone/长窗/输入规范/采样顺序/监督预算/选点主指标；保留辅助头和fusion supervision时要写清到底改变哪些目标项，不能让骨干或容量变化混成Mel收益。只比较联合任务增益，不宣称普通联合声学监督或门控本身创新。最终结构、种子、AMP/梯度裁剪、optimizer/scheduler、目标权重、平滑/常量通道规则和epoch规则由协调另一次冻结，当前不实现/执行新NN工程。

原TRAIN EEG规范可直接复用；envelope保留物理尺度，不用VAL目标统计构造部署逆变换。Mel若需列规范，只能由原TRAIN实际使用的source/时间支持拟合，并明确按record重复权重还是唯一source权重；VAL不参与统计。同source_family跨TRAIN/VAL和反复开发暴露沿现split保留，不把它称作者的跨人跨刺激划分。文章的逐record目标标准化、pooled相关及sum(env,Mel)选点都与当前物理49人宏指标不同，不能照搬后冒称公平同协议。

[作者仓库](https://github.com/xuxiran/SHINE)当前只公开README并说明代码将发布，没有可冻结的官方训练实现/许可代码包。本路线只能是按论文自写的、严格标注差异的adaptation；模型细节不全或可用参数数目相符都不能证明等价。原数据载荷/规范参数/未来特征仍仅2203，旧test/外部继续关闭；D43归档完成后按协调具体决定进入下一步，不另列架构/超参网格。
