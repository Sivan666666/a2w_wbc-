# 恢复与版本绑定

实际训练分支experiment/a2wz1-unifp-full20k，工作区两端code-unifp-full20k-20261123，GPU执行提交52ed786bd5b76fca81aa177724ee9f813c235523。评测工作区code-unifp-full20k-eval-20261123，7组GPU执行提交438e0ef99bb740aefe810ab6fea618bf56ba238e。后续报告/分析修改不回写已执行源码；最终提交及源差异见INDEX/source。

正式run-07的输入是run-06/models/model_0.pt：本轮随机初始化、无已完成更新、两个Adam为空的状态，不是历史训练模型。其SHA由run-07/launch.json与resume.json绑定。run-06的部分优化状态仅保留在failure-state.pt，未恢复。

检查点version2保存模型、双Adam、实际学习率、global/common计数、command_ranges及累计日志计数，额外记录recipe/recipe_sha256。每更新写原子last_complete，每200绝对更新保存周期模型。恢复先精确比较模型、双Adam和training_state；物理回合、观测历史和RNG重新建立，不声称逐轨迹连续。run-07没有中途恢复或重算。

最终model_20000.pt：iter20000，global_steps480001，tot_timesteps1966080000；双Adam各400000步，实际LR2.2500000000000008e-5。SHA256为863e7308d2374745b28030dfe376744a98a6ea9c91cd526956879ed6757a6788。

复用需同时核对源码提交/文件SHA、有效配置与模型SHA，不能仅凭recipe摘要推断任意后改源码仍等价。本轮启动器是阶段专用入口，目标累计20000；后续新增训练或任务配方变化需新的任务书、run和交付，不能覆盖本包。

旧交付a2wz1-unifp-full20k-startup-failure-20261123保持只读，新包记录前后版本关联。训练已结束，所有GPU作业已退出，冻结后不回写。
