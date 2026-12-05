# D44 执行者完整复核

2026-12-04。执行者已逐张实际查看六张canonical PNG，逐表核对360轮、44宏状态与全部配对/成本；没有新数组读取、NN、优化或重新标定。技术与证据可交付 **PASS_WITH_LIMITATIONS**，主相关性能 **NO_GO**，科研goal ACTIVE，不代表SOTA完成。

## Technical validation

六fresh fit各60轮/185160更新，总1110960，真实自身身份与Popen.EXIT0一致；root及finalize真退出齐。426TRAIN/49VAL/752块/2887631支持不变，475record allowlist；3seed公共backbone初始化SHA配对。全部6fit×2状态×3头=36个selected/final分支指标，再加六selected标定和两固定ensemble，共44宏/33088块/2156人行/220story行，Mel180band/8820人带/135360块带、360轮、147人配对/49均人、20组配对完整。元数据与统计文件按明确白名单镜像，PT/NPY/NPZ/norm/a,b全部serveronly。

协调预冻独立审计已真实PASS/EXIT0：140255检查，评分max1.77636e−15，有限12 B8 NN max1.42109e−14，累计moment绝对1.49e−7按原abs+rel门通过；不是全EEG或全部中间权重重放。规范全TRAIN、六已存TRAIN预测OLS及全选点/调度/保存状态均实际覆盖，0VAL系数拟合。首次FROZEN镜像字节差异中止和server_mirror原件保留，不冒称科研失败/复算。

## Acceptance validation

EM−E三seed r均负而标定MSE均负；逐人seed均值r29负20正、MSE23升26降。五story四个均r负，podcast30正且有较大MSE降低；story与person混杂，未据此选择部署。selected峰在7–10轮、末轮均r降，完整onlineTRAIN下降和lr变化只支持有限轨迹描述，未宣称唯一退化机制或充分全局收敛。E3/EM3是单一三专家波形系统，不是三次独立验证，均未过C6更强性能门。raw/标定/final/分支的尺度不可静默混用。

图1双指标相反和raw尺度；图2完整60轮而非峰附近选段；图3全49人及五story反例；图4local/context/Mel头为诊断非独立架构消融；图5同支持但非同训练/时间权限/专家数量比较；图6科学wall、CPU、队列与IO存量边界。六图均实际查看可读，原V01图5/6保留；仅图5标题改为项目旧报告参照、图6图例移到柱图外的布局V02，数值表不变，没有因结果增矩阵。

## Parent consistency

原SS07/PUB-01范围与公开数据边界不变；旧test/外部/患者关闭。现有64Hz预处理EEG、全30秒未来上下文，明确SHINE-inspired自写adaptation而非官方复现或新方法。完整负结果不触发自动新fit/更改Mel权重/窗口/纳入人群。下一科学方向需协调根据完整证据另定。完成当前交付并不完成科研goal。

执行者复核不冒充协调最终全文/图文审阅；独立审计和原真退出已可追溯。完整档案须纳入随后真实COORDINATOR_FINAL_REVIEW，不能提前写已完成归档或浏览器渲染检查。
