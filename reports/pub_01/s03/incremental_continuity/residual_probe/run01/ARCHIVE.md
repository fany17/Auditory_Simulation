# D37 完整中文诊断归档

zongjie run_id：`20261203_pub01_s03_ss07_residual_probe`。[完整HTML](E:/实验室-科研工作-文件/00_ChatGPT/CodexResult/Result/runs/20261203_pub01_s03_ss07_residual_probe/report.html)；[总索引](E:/实验室-科研工作-文件/00_ChatGPT/CodexResult/Result/index.html)。

绑定自有完整结果commit `12311bab4f0370b9cfdff2a9acaa21d2949c94e7`；协调实际独立审计、四图/全文终验commit `ee2aeb4`纳入完整包。HTML包含四canonical图与逐图中文解释、六份完整中文正文/审阅，11规则、8选择、24配对family、12留family等主表不截断；全部124,524 inner段、12,683 outer段及人员表保留为原CSV。不是仅把源文件打包而省略科研解释。

HTML58,563 B，SHA `355775ec5f0923b194fad007e724855c32d65330f8f8a287db6fdb6bf6bff450`。SOURCE_BUNDLE.zip 50,698,819 B，SHA `12a20a4d8494836f206f8a5c3c83d15938e750d470b566474f8b2abd54c68cff`。source_bundle自身3,527文件/132,796,631 B；ZIP另含866,630 B的来源清单，共3,528成员/133,663,261 B展开量，两种计数明确区分。包内完整REPORT仍为SHA `4310cd8c5fc0d70181091a673f5db1dcb1a883c735c1afa8928e5d85f8308d54`。

实际通过ZIP CRC、每source文件大小/SHA、21个本地src/href/data-src链接（0缺失）、4张有src主图+1空modal、6份完整文档；没有声称浏览器渲染实测。构建源、摘要、提交和首次失败证据保留于归档`ARCHIVE_BUILD_EVIDENCE`。

首次构建把证据目录预建在目标run内，工具按“目标run必须不存在”规则在初始化阶段拒绝，未生成HTML或改动科研。该仅含证据的目录已可恢复移到Result/build_staging/d37_v01_failed，V02使用目标之外的staging，实际成功生成本归档；没有覆盖旧归档、删除文件或重跑科学。后置只补ZIP成员/清单计数字段，没有重生HTML/ZIP。

只保存原有轻量代码、配置、路径/stamp、结构化标量、图文和历史证据；没有EEG、权重、OOF数组、ridge系数/截距、TRAIN norm/响应均值数组或无明确再发布许可的HQ作者源回传。上游D36归档作为可核验轻量来源基底保留，继承关系在清单中明确。

科学结论保持：当前短lead共享线性残差没有超过固定C，三seed、四family均r下降；截距解释绝大部分MSE收益。技术/有限科学/图文PASS_WITH_LIMITATIONS，性能候选NO_GO，goal ACTIVE。归档不授权下一λ、lag或神经训练矩阵。
