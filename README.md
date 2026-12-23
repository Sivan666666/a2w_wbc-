# A2W + NERO 全身残差控制

本分支保存 2026-12-23 的七轴 NERO 横向夹爪仿真训练版本 `nero_v13_n1_horizontal_nr1_nf9`。冻结 V13 Full 横向 N1 20K 母策略和 NF9 6K 估力器，只更新 NR1 分频全身残差策略和两个 Critic。

## 启动

在已配置 Isaac Sim 5.1、Isaac Lab、PyTorch 和 CUDA 的 Linux 环境中，从仓库根目录运行。指定可见的单张 GPU，并使用尚未创建的输出目录。

```bash
export NERO_CHECKPOINT_DIR="$PWD/checkpoints"
CUDA_VISIBLE_DEVICES=0 bash scripts/train_nero.sh outputs/nero_nr1_nf9
```

启动前需要将以下两个原始训练检查点放入 `NERO_CHECKPOINT_DIR`。本次仅发布源码、仿真资产和评测日程，未上传 NERO 权重。[启动脚本](scripts/train_nero.sh) 会先核对两份权重和随机日程的 SHA-256。

| 文件 | 用途 |
| --- | --- |
| `horizontal_20000.pt` | V13 Full 横向 N1 母策略，20,000 轮 |
| `nf9_6000.pt` | NF9 关节置信度加权动量观测器，6,000 轮 |

## 训练配置

- [机器人资产](source/LeggedManip_Lab/LeggedManip_Lab/assets/a2w_nero)包含 URDF 和网格。动作顺序为 12 个腿关节、7 个机械臂关节、4 个轮子。仿真参数不作为真机额定值。
- [NF9 估力器](reproduction/apn_force/observer.py)结合移动基座动量观测、关节力矩修正和加权求解。[NR1 残差](reproduction/apn_force/residual.py)对机械臂直接修正，对腿和轮子低通滤波。
- [混合施力](reproduction/force_control/mixed.py)按 55% 直接外力、20% 独立弹簧、25% 无外力抽样。
- [提速配置](reproduction/apn_force/benchopts.py)使用 `full_speed_comreward_v1`。种子 43，4096 个环境，每轮 24 步，策略 50 Hz，物理仿真 200 Hz，目标 20,000 轮。

## 评测

[训练入口](reproduction/apn_force/run.py)每 500 轮保存检查点，2K、5K、10K、20K 运行固定和随机 EE 评测。结果写入输出目录的 `nero_review_*.json`。

- 随机 EE 在目标切换前取最后 50 帧。分别查看 `no_load_last_second` 和 `held_load_last_second`。其中 `continuous_2cm_3deg_fraction` 要求整秒每一帧同时满足位置误差 ≤2 cm 和姿态误差 ≤3°。
- `force_mean_N` 中的 `steady` 仅包含整秒有效且持续受力的窗口，`active` 覆盖全部有效受力帧，`free` 表示无力误报。三项均为三维力误差范数的均值，按真值力模长大于 0.01 N 判定受力。

仓库中保留了 [learning-compliance 的历史 Z1 文件](https://github.com/Sivan666666/a2w_wbc-/tree/learning-compliance)，其中的模型与 NERO 动作维度不兼容。
