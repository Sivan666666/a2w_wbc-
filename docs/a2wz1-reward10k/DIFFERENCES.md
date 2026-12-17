# 相对d94aecd的差异
研究改动仅为REWARD_MAPPING.md中列明的底盘/腿轮奖励公式、权重、分组和软限位奖励阈值；没有更改硬限位、控制目标、观察或动作维度。腿/轮加速度测量按外部物理步语义，臂保留原控制步语义。
工程证据：增加物理子步前速度快照、原始奖励输入/输出记录、实际推搡触发日志、源路径与有效权重断言、独立运行及报告工具。均不引入随机采样，不修改原PPO/双优化器、末端力链或原环境构建。
CPU检查逐字节核验算法、B2环境、URDF、碰撞过滤、原评测统计；逐AST核验A2W的create_sim、_create_envs、_reset_dofs、compute_observations、_process_rigid_body_props和_process_dof_props保持。
与上轮同迭代检查点按同协议描述比较，不能将多个奖励项的联合效果分别归因。初始网络和冻结环境张量逐项比对另见initial-network-check.json；不宣称完整物理状态/RNG或轨迹严格配对。
