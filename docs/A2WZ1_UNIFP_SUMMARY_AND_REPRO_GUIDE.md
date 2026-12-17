# A2W+Z1 × UniFP 项目总览、演化路线与完整复现交接指南

- **适用对象**：后续接手本项目的**新方案对话**与**新执行对话**（可在 5 分钟内理清版本谱系、直接复现训练/评测/录像，并无缝续接下一步研发）
- **当前主线锚点（2026-12-08）**：`main` 分支（[README.md](../README.md)、[AGENTS.md](../AGENTS.md)、[docs/handoff/README.md](handoff/README.md)）
- **核心远程仓库**：
  - 主开发仓（保留完整 Git 历史与 51 个标签）：`origin` → `git@github.com:YuFei-yuu/unifp-a2w.git`
  - 原论文上游参考：`upstream` → `https://github.com/unified-force/UniFP.git`
  - 历史遗留隔离工作区：`code-*` 目录为早期只读快照，**严禁在其中继续开发**

---

## 1. 项目总览与当前双里程碑定位

本项目面向四轮腿 + 六自由度机械臂机器人 **A2W+Z1（32 刚体、23 自由度：12 腿 + 6 臂 + 4 轮 + 1 动夹爪，整机 54.617 kg）**，将四足点足-机械臂全身力位控制框架 **UniFP（CoRL 2025）** 与 **a2w_wbc-（Hip-A 轮足全身末端跟踪）** 深度融合，在 **Isaac Gym `1.0rc3`（PhysX 4）** 上打通了以下核心能力：

1. **四轮稳定贴地与高速差速转向**：零非轮碰撞、无静摩擦漂移、急转弯轮姿端正（Stage 1 `TurnParity M10K` 已验收并合入 `main`）。
2. **无六维力传感器的纯本体 3D 末端力估计**：基于 `24×71D` 纯本体历史 + `.detach()` 梯度隔离，实时预测局部水平 `base_yaw` 系 `[v_base, F_ee]`，抗随机物理域随机化（DR）与传感器噪声稳健。
3. **正交导纳柔顺施力与顶墙力平衡**：采用 $K_p = 200\text{ N/m}$ 虚拟弹簧导纳模型，$\mathbf{p}_{\text{tgt}} = \operatorname{clamp}_{\text{ws}}\!\big(\mathbf{p}_{\text{raw}} + (\mathbf{F}_{\text{ext}} + R_{\text{yaw}}\mathbf{F}_{\text{cmd}})/K_p\big)$，支持被动顺从让位、主动施力及零净位移的“顶墙力平衡（$\mathbf{F}_{\text{ext}} + R_{\text{yaw}}\mathbf{F}_{\text{cmd}} = \mathbf{0}$）”，并透传 `jointGripper` 上层开合（`Kp=64, Kd=1.5`）。
4. **任务条件化姿态切换与百牛量程验证**：末端举高且无大力时保持水平站姿（`0°–7.7°`），低位够地或顶推 `60–100 N` 大力时自然前压/鞠躬（`+24°–30°`）以辅助施力。

### 当前建议引用的两个基准模型定位（不可混用）

| 模型定位 | 对应分支 / 提交 | 服务器原位权重（唯一真实存储，SHA256 前 12 位） | 适用场景与关键特性 |
|---|---|---|---|
| **当前 `≤40 N` 最稳健作业基线（Stage 2.1 M5K）** | `exp/a2wz1-stage2p1-force-polish-5k-20261205`<br>`0f6b9f6fbaf71e1d1db7ff81a2032ae4e7b34f57` | `/data/zyf/unifp/runs/a2wz1-stage2p1-train-a01/models/model_5000.pt`<br>(`e25fdf8cfb2c`, `18,879,140 B`) | **384 回合零摔倒（`0/0`）**、全空间稳态跟踪 **`2.41 cm`**、世界系 `ee_offset_m = 0.0717 / 0.0777 m`（优于原 UniFP `20K`）、`+5/10 N X` 死区已打通；仅高位空载保持静态前倾 `+14.6°–19.6°`，量程上限 `40 N` |
| **当前 `main` 最新前沿版：`≤100 N` + 条件化姿态（Stage 2.2 M10K）** | `main`（合自 `exp/a2wz1-stage2p2-condpose-force100n-10k-20261206` @ `dd22ce76`） | `/data/zyf/unifp/runs/a2wz1-stage2p2-train-a02/models/model_10000.pt`<br>(`1a40a4d62fbb`, `18,879,502 B`) | **打通高位水平（`0°–7.7°`）+ 低位/百牛前压（`+24°–30°`）**、**100 N 顶墙平衡零摔倒（误差 `5.05 cm ≈ 10.1 N`）**、全量程同分母相对力估误差 **`23.82%`**（`45–100 N` 段 `20.06%`）；但各向同性全向 `100 N` 触发下蹲（`0.40 m`）与 PPO 熵膨胀（`9.16 → 19.10`），满 DR 随机回合有偶发翻车（`9 / 27`）与小力死区回弹 |

---

## 2. 从 `a2w_wbc-` 与 `UniFP` 走到当前成功的技术演进链

```mermaid
flowchart LR
  U["Stage 0: 原论文 UniFP B2+Z1 复现\n(cont20k, 点足 +-60N, eval_metrics.py)"] --> S2
  A["Stage 1: a2w_wbc- Hip-A 1:1 移植 + TurnParity\n(Isaac Gym 1.0rc3, 30 项轮姿基座)"] --> S2["Stage 2: 零初始化扩维热启动 + .detach() 估计器\n+ 动夹爪 + 3D 力课程 (<=40N)"]
  S2 --> S21["Stage 2.1: 3 项外科修复\n(拆 45.6deg 悬崖 + 35deg 软围栏 + 正交 base_yaw + 分层小力)"]
  S21 --> S22["Stage 2.2 (当前 main): 条件化姿态权重\n+ 平滑扩程至 100 N"]
```

为什么能一路走通、而不是直接在平地强上全部 UniFP 项？关键在于以下四次“关键工程-算法拐点”：

### 2.1 Stage 0：原 UniFP 基准与不可篡改评测口径确立
- **源码与基线**：[b2z1_pos_force_config.py](../legged_gym/envs/b2/b2z1_pos_force_config.py)、[legged_robot_b2z1_pos_force.py](../legged_gym/envs/b2/legged_robot_b2z1_pos_force.py)、[bootstrap/eval_metrics.py](../bootstrap/eval_metrics.py)。
- **关键经验**：
  - 早期尝试直接将原 UniFP B2+Z1 全量奖励与推基座套到轮足 A2W+Z1 上（`a2wz1-unifp-full20k`、`a2wz1-reward10k`、`a2wz1-physical-rand10k` 等），均因轮式地形接触、点足步态假定冲突而轮姿严重退化。
  - **严格保留的资产**：[bootstrap/eval_metrics.py](../bootstrap/eval_metrics.py) 成为全项目不可触碰的“物理量统一评测尺”（`summarize()` + `offset_target()` + `validate_raw()`，在 Stage 2 / 2.1 / 2.2 全程维持 `0` 行改动）。

### 2.2 Stage 1：先做纯净末端+轮姿基座（`TurnParity M10K`）
- **核心做法**（[hipa_source_config.py](../legged_gym/envs/a2w/hipa_source_config.py)、[hipa_source_task.py](../legged_gym/envs/a2w/hipa_source_task.py)、[hipa_sym_config.py](../legged_gym/envs/a2w/hipa_sym_config.py)、[hipa_turn_config.py](../legged_gym/envs/a2w/hipa_turn_config.py)、[hipa_turn_task.py](../legged_gym/envs/a2w/hipa_turn_task.py)）：
  - 先用纯视觉-运动基座 **`a2w_wbc-`（Hip-A, `5d1555f`）** 在 Isaac Gym `1.0rc3` 上做 1:1 物理与奖励还原（28 项上游 Hip-A 奖励），不加任何力估计与外力课程。
  - 解决两处仿真物理鸿沟：① PhysX 4 `eAVERAGE` 材质合并导致静摩擦微观滑动（设地面 `0.5` + 机器人 `[0.5, 1.9]` + `num_velocity_iterations=2`，并保留 `shape_torsion/rolling_friction=0.0`、`collapse_fixed_joints=False`、`thickness=0.0`）；② 最小化仅增 2 项轮足对称/防碰项（`thigh_calf_mirror=-0.2`, `collision=-0.5`，总计 30 项），配合 4 组 `DelayedPD`（`0..4` 子步延迟）与 `31-body` URDF（[a2wz1_hipa_turn.urdf](../resources/robots/a2wz1/urdf/a2wz1_hipa_turn.urdf)）。
  - 经作者标准轨迹 `record48` & `simdemo60` 视频验收零摔倒、零非轮碰撞、转弯轮姿达标后，经 `--no-ff` 合入 `main`（提交 `91aef4a1`，标签 `milestone/a2wz1-stage1-wheel-posture-accepted-20261204`）。

### 2.3 Stage 2：在不破坏轮姿的前提下，零初始化扩维接入 UniFP 力控体系
- **核心架构**（[stage2_force_config.py](../legged_gym/envs/a2w/stage2_force_config.py)、[stage2_force_task.py](../legged_gym/envs/a2w/stage2_force_task.py)、[rsl_rl_stage2](../legged_gym/b2_gym_learn/rsl_rl_stage2/)）：
  - **网络零初始化扩维热启动**：Stage 1 Actor 为 `3×78D = 234D -> 22D`，Stage 2 扩为 `(3×84D = 252D) + 6D estimator = 258D -> 22D`（新增期望力 `F_cmd 3D` 与动夹爪观测 `q_g, dq_g, q_g_cmd`）。所有新输入列权重严格初始化为 `0.0`，经纯 CPU 预检保证 **`update 0` 动作等价误差严格等于 `0.0`（`< 1e-6`）**。
  - **安全冻结与平滑解冻**（[rsl_rl_stage2/ppo.py](../legged_gym/b2_gym_learn/rsl_rl_stage2/ppo.py)）：前 `500` updates 冻结 Actor，只训练 Critic（`131D` 特权无噪）与 Estimator（`24×71D -> 6D`）；在第 `501` 步解冻时**必须将学习率重置至 `lr_min = 1.0e-5` 并开启 `kl_mean > 0.2` 保护**（否则沿用 `1.0e-3` 会直接产生 `mean_kl = 849` 冲击毁掉热启动，见 `train-a02` 失败教训）。解冻瞬时实测 `mean_kl = 0.0101`。
  - **严格 `.detach()` 监督梯度隔离**：Estimator 仅由监督损失 $\mathcal{L}_{\text{est}}$ 驱动、输出经 `.detach()` 送入 Actor，保证策略梯度不污染力感知物理标定。
  - **三维力课程与动夹爪**：`0..999` 零力热身、`1000..3000` 线性增至单轴 `±30 N` / 合力 `≤40 N`（`25%` 零力、`25%` 被动、`25%` 主动、`12.5%` 独立叠加、`12.5%` 顶墙平衡），加上水平外力驻车轮豁免 $\exp(-\|\mathbf{F}_{\text{ext},xy}\|/10.0)$ 与 WC4 可动 `jointGripper` 上层透传 PD（`[a2wz1_stage2_force.urdf](../resources/robots/a2wz1/urdf/a2wz1_stage2_force.urdf)`）。

### 2.4 Stage 2.1：3 项外科修复彻底清零 `40 N` 擦线与几何偏差
Stage 2 同口径 UniFP 评测暴露了 3 个精确可定位问题，Stage 2.1（[stage2p1_force_config.py](../legged_gym/envs/a2w/stage2p1_force_config.py)、[stage2p1_force_task.py](../legged_gym/envs/a2w/stage2p1_force_task.py)）通过 5,000 updates 短程热启动精准修复：
1. **拆除 `45.57°` 免罚 Reward Hack + 新增 `35°` 软围栏**：原版 `_reward_arm_deviation` 与 `_reward_thigh_calf_deviation` 含有 `(-projected_gravity[:, 2] > 0.7)` 硬截断（$\arccos(0.7) = 45.57^\circ$），导致策略故意扎头越过 `45.6°` 贴着 `57.3°` 终止线拿免罚分；移除该门控并新增 `tilt_comfort = -8.0 * max(0, tilt_rad - 0.61)^2`（`≤35°` 严格为 0，保留前压借力），384 回合非超时终止从 **`9 → 0`**。
2. **正交水平 `base_yaw` 对齐**：将 `ee_pos_hybrid`、`ee_raw_world` 与 `_compute_admittance_target` 的水平参考由倾斜 `link0_quat_w` 改为水平 `base_yaw_quat`（锚定 `link0_pos_w`，`z` 为世界高度），数学保证 $\lVert\mathbf{e}_{\text{hybrid}}\rVert_2 \equiv \lVert\mathbf{e}_{\text{world}}\rVert_2$（CPU 验证差 `2.38e-7 m`），世界系 `ee_offset_m` 瞬间腰斩 **`-55%`**。
3. **分层小力采样**：改为 `35% [3, 15] N` + `65% [15, 40] N` 且混入 `30%` 纯单轴，打破原 3D 立方体小力单轴不足 `0.1%` 的数据饥饿，使 `+10 N X` 延迟从 `None` 改善为 `165–180 ms`。

### 2.5 Stage 2.2：条件化姿态与平滑扩程至 `100 N`
针对 Stage 2.1 高位空载静态前倾 `+14.6°–19.6°` 与 `40 N` 量程限制，Stage 2.2（[stage2p2_force_config.py](../legged_gym/envs/a2w/stage2p2_force_config.py)、[stage2p2_force_task.py](../legged_gym/envs/a2w/stage2p2_force_task.py)）同构热启动续训 10,000 updates：
1. **任务条件化 `orientation` 权重**：
   $$w_{\text{ori}}(z_{\text{tgt}}, F) = -\Big(0.5 + 2.5 \cdot \operatorname{smoothstep}(z_{\text{tgt}}, 0.40, 0.65) \cdot \exp\big(-(\max(\|\mathbf{F}_{\text{ext}}\|, \|\mathbf{F}_{\text{cmd}}\|)/15.0)^2\big)\Big)$$
   用 `max(||F_ext||, ||F_cmd||)` 识别“顶墙力平衡”，实现高位无大力水平（`-3.0`）、低位或大力前压（`-0.5`）。
2. **`40 N → 100 N` 三段课程 + `0.40 s` 斜坡**：`u=0..199` 冻结保持 `40 N`、`u=200..3200` 线性扩至单轴/合力 `100 N`、`u=3200..10000` 满 `100 N`；三段采样 `25% [3,15] / 35% [15,45] / 40% [45,100] N`（`20%` 顶墙平衡），`0.40 s` 梯形斜坡将训练尖峰降至 **`0`**。

---

## 3. 全阶段量化成果汇总（统一 `bootstrap/eval_metrics.py` 同分母口径）

> **关键公式约定（务必遵守）**：`eval_metrics.py` 导出的 `exposure.external_vector_rms_N` 是在全部主样本 `all` 上计算的（被零外力样本稀释）；计算非零外力桶的**严格同分母相对力误差**必须先还原非零外力真 RMS：
> $$\text{ext\_rms\_nonzero} = \frac{\text{external\_vector\_rms\_N}}{\sqrt{\text{external\_nonzero} / \text{samples\_main}}}, \qquad \text{rel\_nz} = \frac{\text{nonzero\_external.vector\_rmse}}{\text{ext\_rms\_nonzero}}$$

### 3.1 套件 A：64 envs × 60 s（前 5 s 预热 + 55 s 主窗口 × 3 seeds = 528,000 样本/条件，有噪 + 全 DR）

| 核心指标 | 原 UniFP `20K` (点足 `±60 N`) | Stage 2 M10K (`≤40 N`) | **Stage 2.1 M5K (`≤40 N` 最稳)** | **Stage 2.2 M10K (`≤100 N` 前沿)** |
|---|---:|---:|---:|---:|
| `noforce` 非超时终止（3 seeds） | `0 / 0 / 0` | `0 / 0 / 3` (全 pitch) | **`0 / 0 / 0`** | `2 / 2 / 5`（共 9：`4 roll + 5 pitch`） |
| `noforce` 零外力估测 RMSE / L2 (N) | `2.82 / 1.82` | **`1.30`** / `0.61` | `1.40 / 0.78` | `1.51` / **`0.68`** |
| `noforce` 世界系 `ee_offset_m` L2 / RMSE (cm) | `5.25 / 6.07` | `12.17 / 16.12` | **`3.32`** *(稳态 `2.41`)* / `7.17` | `3.77` *(稳态 `2.82`)* / `7.52` |
| `noforce` 高位 `z ≥ 0.85 m` 俯仰均值 / `<10°` 占比 | — | `+13.8° / 33.9%` | `+14.6° / 28.9%` | **`+7.74° / 58.7%`** |
| `noforce` 底盘 `vx` / `yaw` RMSE | — / `0.131` | `0.099 / 0.123` | `0.086` / **`0.111`** | **`0.084`** / `0.144` |
| `force` 非超时终止（3 seeds） | `0 / 0 / 1` | `1 / 3 / 2` (全 pitch) | **`0 / 0 / 0`** | `11 / 8 / 8`（共 27：`8 contact + 14 roll + 5 pitch`） |
| `force` 真实非零外力 RMS（测试负载） | `36.35 N` | `27.91 N` | `21.62 N` | **`46.74 N`** |
| `force` 零 / 非零 / 全量 `estF` RMSE (N) | `3.12 / 11.80 / 10.69` | `1.70 / 8.01 / 5.69` | **`1.56 / 7.04 / 5.12`** | `1.89 / 11.13 / 8.28` (`L2: 0.80 / 8.59 / 5.01`) |
| **`force` 严格同分母相对力误差 (`nz` · `all`)** | `32.45% · 32.70%` | `28.71% · 29.38%` | `32.55% · 33.32%` | **`23.81% · 24.09%`**（`45–100 N` 段 **`20.06%`**） |
| `force` 世界系 `ee_offset_m` L2 / RMSE (cm) | `8.46 / 10.45` | `12.94 / 16.90` | **`4.24 / 7.77`** | `7.44 / 12.55` *(超臂展 `80–100 N` 触发裁剪)* |
| `force` 去除臂展硬裁剪 `ee_internal` L2 / RMSE (cm) | — | `— / 16.07` | **`3.79 / 7.24`** (`eqF 7.6 / 14.5 N`) | **`5.93 / 9.91`** (`eqF 11.9 / 19.8 N`) |
| `force` 底盘 `vx` / `yaw` RMSE | — / `0.140` | `0.095 / 0.122` | **`0.089 / 0.118`** | `0.100 / 0.208` |

### 3.2 套件 B（PLAY-DR 有噪固定力谱，全员 `0` 摔倒）与作者轨迹对照
- **小力（`5–10 N`）**：Stage 2.1 `estF = 2.44 N (L2 2.17 N)`、`eeInt = 2.09 cm (eqF 4.2 N)`，显着优于 Stage 2 与 Stage 2.2（Stage 2.2 回弹至 `estF = 3.90 N`）。
- **中力（`15–30 N` 被动/主动/顶墙平衡）**：Stage 2.1 与 Stage 2.2 `estF L2 ≈ 2.8–3.5 N`、`eeInt ≈ 1.7–3.5 cm (eqF 3.4–6.9 N)`，主动自发力误报 `< 0.6 N`。
- **大力（`60–100 N`，仅 Stage 2.2）**：被动 `estF = 9.83 N (L2 8.58 N)`、`eeInt = 5.97 cm`；主动自发力误报 **`0.51 N`**；**`60 / 80 / 100 N` 顶墙力平衡（`B37–B39`）** `eeW = 5.05–6.73 cm (eqF 10.1–13.5 N)`、`estF = 8.15–16.03 N`、`pitch = +26.4° → +29.8°`；**`B40` 高位 `0.85 m` 零力** `pitch = +1.1° / +1.4°`、`eeW = 1.95–2.17 cm`。

---

## 4. 完整复现指南（源码结构 + 环境 + 精确命令）

### 4.1 目录与源码地图
- **任务配置与环境**：
  - Stage 1：[hipa_source_{config,task}.py](../legged_gym/envs/a2w/hipa_source_config.py)、[hipa_sym_{config,task}.py](../legged_gym/envs/a2w/hipa_sym_config.py)、[hipa_turn_{config,task}.py](../legged_gym/envs/a2w/hipa_turn_config.py)
  - Stage 2 / 2.1 / 2.2：[stage2_force_{config,task}.py](../legged_gym/envs/a2w/stage2_force_config.py)、[stage2p1_force_{config,task}.py](../legged_gym/envs/a2w/stage2p1_force_config.py)、[stage2p2_force_{config,task}.py](../legged_gym/envs/a2w/stage2p2_force_config.py)
- **学习器与评测**：
  - Stage 2 PPO + 估计器：[legged_gym/b2_gym_learn/rsl_rl_stage2/](../legged_gym/b2_gym_learn/rsl_rl_stage2/)（`actor_critic.py`, `ppo.py`, `rollout_storage.py`, `runner.py`）
  - 统一物理度量（禁改）：[bootstrap/eval_metrics.py](../bootstrap/eval_metrics.py)
  - UniFP 同口径套件 A + B 评测核心：[bootstrap/stage2_unifp_parity_eval.py](../bootstrap/stage2_unifp_parity_eval.py)
  - 回归/基准/视频评测核心：[bootstrap/stage2_force_eval.py](../bootstrap/stage2_force_eval.py)
  - 阶段启动器与分析器：`bootstrap/{hipa_turn,stage2_force,stage2p1,stage2p2}_{preflight,train,launch,analyze}.py`

### 4.2 服务器环境与公共安全激活
所有仿真、训练与评测均在 `ssh pro5000` 的 `/data/zyf/unifp` 下执行：
```bash
cd /data/zyf/unifp/code
source bootstrap/activate.sh   # 统一设为 /data/zyf/unifp/envs/unifp/bin/python + CUDA 12.8 Blackwell + 离线 WANDB
```
- **仅做纯 CPU 预检/后处理分析**时，务必先隐藏 GPU：`unset UNIFP_GPU_UUID && export CUDA_VISIBLE_DEVICES=""`。
- **启动任何 GPU 命令**前：① 确认 `df -h / /data`（`/` ≥ `1.5 GiB`、`/data` 充足）；② 连续 3 次核对 `nvidia-smi` 满足 `GEMINI.md` 共享低负载 GPU 规则（`<1024 MiB` & `<10%` 利用率），所有 `*_launch.py` 会自动持有 `/data/zyf/video2door/.repro/locks/<GPU-UUID>.lock` 并通过 `UNIFP_GPU_UUID` 映射 `cuda:0` 与 Vulkan UUID。

### 4.3 方案 A：复用现有权重，直接复现最新 Stage 2.2（或 Stage 2.1）评测与视频
只需确认对应阶段支线（`main` 已含全部 Stage 1..2.2 启动器与任务类）同步至 `/data/zyf/unifp/code`（`dirty = 0`）：

```bash
# 0. 纯 CPU 预检（无需 GPU）
unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="" python bootstrap/stage2p2_preflight.py

# 1. 指定已核验空闲的 <GPU_UUID> 和 Stage 2.2 权重（也可替换为 Stage 2.1 权重 + stage2p1_launch.py）
GPU_UUID="GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
CKPT="/data/zyf/unifp/runs/a2wz1-stage2p2-train-a02/models/model_10000.pt"

# 2. 套件 A：UniFP 同口径 3 seeds × noforce / force（6 组，各 ~60-85s）
for s in 1 2 3; do
  python bootstrap/stage2p2_launch.py --run-id repro-s2p2-a-nf-s$s --gpu $GPU_UUID --mode suite_a_noforce --seed $s --checkpoint $CKPT --max-seconds 600
  python bootstrap/stage2p2_launch.py --run-id repro-s2p2-a-f-s$s  --gpu $GPU_UUID --mode suite_a_force   --seed $s --checkpoint $CKPT --max-seconds 600
done

# 3. 套件 B（42 工况力谱 No-DR & PLAY-DR）+ 无头作者回归 + 2 支 60s 演示视频
python bootstrap/stage2p2_launch.py --run-id repro-s2p2-b-nodr   --gpu $GPU_UUID --mode suite_b_nodr               --seed 1 --checkpoint $CKPT --max-seconds 600
python bootstrap/stage2p2_launch.py --run-id repro-s2p2-b-playdr --gpu $GPU_UUID --mode suite_b_playdr             --seed 1 --checkpoint $CKPT --max-seconds 600
python bootstrap/stage2p2_launch.py --run-id repro-s2p2-rec48    --gpu $GPU_UUID --mode eval_record48_metrics      --seed 1 --checkpoint $CKPT --max-seconds 600
python bootstrap/stage2p2_launch.py --run-id repro-s2p2-sim60    --gpu $GPU_UUID --mode eval_simdemo60_metrics     --seed 1 --checkpoint $CKPT --max-seconds 600
python bootstrap/stage2p2_launch.py --run-id repro-s2p2-ws60     --gpu $GPU_UUID --mode video_workspace_condpose60 --seed 1 --checkpoint $CKPT --max-seconds 600
python bootstrap/stage2p2_launch.py --run-id repro-s2p2-f100n60  --gpu $GPU_UUID --mode video_force100n_60         --seed 1 --checkpoint $CKPT --max-seconds 600
```

> 注：`--run-id` 必须以各 launcher 的 `RUN_PREFIX` 开头（如 `stage2p2_launch.py` 校验 `a2wz1-stage2p2-*`，`stage2p1_launch.py` 校验 `a2wz1-stage2p1-*`），实际运行请使用规范前缀且勿覆盖已有目录；如要同时生成汇总报告，可在全部分析完成后运行对应 `stage2p2_analyze.py`。

### 4.4 方案 B：从零按四阶段重训整条管线（精确复现链）
1. **Stage 1（TurnParity 10K，从头训轮姿，~2.3 h）**：先跑 `python bootstrap/hipa_turn_preflight.py` 与 `contact_probe`，再运行 `python bootstrap/hipa_turn_launch.py --run-id a2wz1-hipa-turn-train-r01 --gpu $GPU_UUID --mode train --seed 42`，产出 `model_10000.pt`。
2. **Stage 2（Force Compliance 10K，热启动扩维 `≤40 N`，~2.5 h）**：运行 `python bootstrap/stage2_force_preflight.py` 后，以 `--warmstart-stage1 <Stage1 model_10000.pt>` 调用 `stage2_force_launch.py --mode train`。
3. **Stage 2.1（Force Polish 5K，外科修复，~1.2 h）**：运行 `python bootstrap/stage2p1_preflight.py` 后，以 `--warmstart-stage2 <Stage2 model_10000.pt>` 调用 `stage2p1_launch.py --mode train --max-seconds 7200`。
4. **Stage 2.2（Conditioned Pose + 100 N 10K，~2.5–3.5 h）**：运行 `python bootstrap/stage2p2_preflight.py` 后，以 `--warmstart-stage2p1 <Stage2.1 model_5000.pt>` 调用 `stage2p2_launch.py --mode train --max-seconds 11400`；若遇单次计时上限触达 `--max-seconds` 中断，可用 `--resume-stage2p2 <model_latest.pt>` 无缝续训至 `10000`。

### 4.5 里程碑产物与 SHA256 校验锚点

| 阶段 | Git 标签 / 提交 | 服务器权重路径 | 字节数 | SHA256 |
|---|---|---|---:|---|
| Stage 1 验收 | `milestone/a2wz1-stage1-wheel-posture-accepted-20261204` (`91aef4a1`, 源 `3561f8d9`) | `/data/zyf/unifp/runs/a2wz1-hipa-turn-train-a03/models/model_10000.pt` | `6,161,900` | `9dd20c6ac3d3d79b012aeea00d2259b501f78acb5346236f712be935ff20f0b4` |
| Stage 2 | `delivery/a2wz1-stage2-force-compliance-10k-20261204` (`00807404`) | `/data/zyf/unifp/runs/a2wz1-stage2-force-train-a03/models/model_10000.pt` | `18,879,374` | `2b7bdbb064fe966f93f5664ac962f24de07abbdda21e53b1c044a6ca2737e75d` |
| Stage 2.1 | `delivery/a2wz1-stage2p1-force-polish-5k-20261205` (`0f6b9f6f`) | `/data/zyf/unifp/runs/a2wz1-stage2p1-train-a01/models/model_5000.pt` | `18,879,140` | `e25fdf8cfb2c231b9db525fdb88eaf72cbca5346bcb9875cf34da400e05bae1e` |
| Stage 2.2 | `delivery/a2wz1-stage2p2-condpose-force100n-10k-20261206` (`dd22ce76`, 已合入 `main`) | `/data/zyf/unifp/runs/a2wz1-stage2p2-train-a02/models/model_10000.pt` | `18,879,502` | `1a40a4d62fbb3b66070fd60d1e3806dfc10ce288443c312a294a60e401d5fb3d` |

---

## 5. 新 Agent 5 分钟快速接手避坑清单

1. **必须先 `import isaacgym` 再 `import torch`**；所有纯 CPU 脚本必须取消 GPU 环境变量并隐藏 CUDA。
2. **禁止修改 `bootstrap/eval_metrics.py`**，任何新评测必须保持其 `validate_raw()` / `summarize()` 与 0-line diff，并用**同分母公式**统计相对力误差。
3. **热启动解冻保护不能漏**：Stage 2 架构下每次冻结后解冻 Actor，都须保留 `lr_min = 1e-5` 重置与 `kl_mean > 0.2` 保护。
4. **本地与服务器 `/data` 现状留意**：本地工作区规范见 [GEMINI.md](../../GEMINI.md)（严格双对话分工：方案对话只读、不改代码/不跑仿真；执行对话按授权 `plans/<plan-id>/` 实施与轻量交付）；服务器 `/data` 截至 2026-12-06 仅余 `~207 GiB (98%)`，下一轮大规模训练前应先请用户授权清理早期已归档负结果过程产物。
5. **下一步技术问题诊断与提精路线**：请紧接着阅读 [A2WZ1_PRECISION_DIAGNOSIS_AND_ROADMAP.md](A2WZ1_PRECISION_DIAGNOSIS_AND_ROADMAP.md)。
