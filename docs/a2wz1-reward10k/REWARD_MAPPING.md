# 旧→新奖励映射
外部固定e7b0ed84ce79ff4b875227f5066f8db890ab8769，deployment/ppo10k/training_reference；继承Base→B2→A2W→WheelV2→Precision。源码及SHA在external/training-reference-e7b0ed8。Precision仅调整末端奖励，不引入本轮。下表权重均在乘控制dt之前，继续UniFP dt加权、不裁剪总奖励。

| 旧项/权重 | 新项/权重与公式 |
|---|---|
| tracking_lin_vel_force_world 2 | tracking_lin_vel 3.5，exp(-||cmdXY-v_bodyXY||²/.25)，直接命令；不含原底盘力偏移/微小命令门控（底盘无显式施力） |
| tracking_ang_vel 1 | 2.5，exp(-(cmdYaw-w_bodyZ)²/.25) |
| base_height -2，(z-.50)² | +.35 exp(-abs(z-.48)/.02)，沿外部原公式使用世界z；粗糙地面不改为新的地形相对高度奖励 |
| 无平坦姿态项 | orientation -.5，projected_gravity_XY平方和 |
| lin_vel_z -1.5 / ang_vel_xy -.02 | -2 / -.05，相同体坐标平方形式 |
| stand_still +.5 / ref_dof_leg +1 / hip_pos -.5 | 关闭；hip_deviation -.1、thigh_calf_deviation -.02，默认角L1和，仅gravityZ<-.7有效 |
| 腿torques -5e-6 | -2e-5，腿力矩平方和；加hip/thigh最大绝对力矩平方各-8e-5，calf -5e-5 |
| 无腿功率项 | leg_power -2e-5，sum(abs(tau*dq)) |
| 腿dof_acc -2.5e-7 / wheel_acc -2.5e-9 | 同权重；外部实际关节加速度语义：最后5ms物理子步速度差/物理dt，而非20ms控制差分 |
| 腿action_rate -.02 / 轮action_rate_wheel -.02 | 各-.01，策略执行动作相邻控制步平方差；保留UniFP执行动作裁剪契约 |
| 腿+臂dof_pos_limits -10，软范围.8 | 腿-1且软范围.9；臂独立-10且范围.8，原公式；连续轮无角度限位成本 |
| 腿+臂torque_limits -.005，阈值.9 | 外部腿无此软限位项，关闭腿部分；臂独立-.005，阈值.9不变 |

轮无力矩、功率或轮速平方成本。原臂dof_acc_arm -4.5e-7仍按控制dt，dof_vel_arm -2e-4、action_rate_arm -.045及臂限位项保留；不新增外部臂力矩/默认姿态项。UniFP tracking_ee_force_world +2和六轴tracking_ee_orientation +1保持。

用户确认保留未指定替换项：alive +1.5、feet_contact_number +2、collision -5、feet_contact_forces -.001、feet_pos_xy -.5、腿dof_vel -8e-4。原已禁用步态项保持禁用。新组合不等于外部完整任务。
