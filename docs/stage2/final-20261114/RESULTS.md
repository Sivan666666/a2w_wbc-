# UniFP 最小 GPU 闭环结果

更新：2026-11-14。**50 次从头训练、5 次恢复诊断和 30 秒闭环录像均已完成；论文力控制性能尚未复现。**

## 运行与预算

运行入口为 `/data/zyf/unifp/code/bootstrap/smoke.py`，套件 `/data/zyf/unifp/runs/unifp-stage2-20261112`。使用128并行环境、seed=1；录像为单环境，加载从头训练的50次模型，未使用恢复诊断的模型替代主线。

全部尝试累计子进程时长 **385.953 秒（约 6.43 分钟）**，包含编译、失败初始化、训练、恢复与录像，低于1800秒预算。失败记录保留，没有通过更换suite ID重置预算。最后三阶段在GPU UUID `GPU-c9b25165-aabc-b3ed-d0fc-fbbd2842b772` 上顺序运行，均退出0。资源查询自动任务 `unifp-gpu` 已删除。

| 尝试/阶段 | 结果 | 退出码 | 子进程秒数 |
|---|---|---|---|
| unifp-stage2-20261112-train50 | process_failed | 1 | 77.047 |
| unifp-stage2-20261112-train50-a2 | process_failed | 1 | 51.384 |
| unifp-stage2-20261112-train50-a3 | foreign_gpu_process_detected | -15 | 21.058 |
| unifp-stage2-20261112-train50-a4 | completed | 0 | 87.368 |
| unifp-stage2-20261112-resume5-a4 | completed | 0 | 66.822 |
| unifp-stage2-20261112-record30-a4 | completed | 0 | 82.274 |

前两次在初始化阶段遇到缺失的Gym欧拉角函数；第三次因新增外部GPU进程而让出资源。均未进入PPO更新、未产生训练检查点。修复使用仓库已有的 `euler_from_quat`，覆盖初始化、观测及两处奖励中的同类调用；欧拉角定义、奖励表达式及权重不变。CPU检查覆盖4/128元素批量输入及遗留缺失调用扫描。Gym Torch扩展已编译，GPU PhysX和CUDA训练已实际运行。

## 模型与恢复诊断

主线模型：`/data/zyf/unifp/runs/unifp-stage2-20261112-train50-a4/train/Nov14_21-12-09_unifp-stage2-20261112-train50-a4/model_50.pt`，SHA256 `1244f603eca9c0f19a4b58a681772ee06e547ca0798d7e3ad83391c39d202610`，检查点迭代字段50。恢复诊断模型：`/data/zyf/unifp/runs/unifp-stage2-20261112-resume5-a4/train/Nov14_21-13-41_unifp-stage2-20261112-resume5-a4/model_55.pt`，SHA256 `9bbf4127cd63cd891c15e67ce7e606755fe28b23995f97202b2845655d98c831`，迭代字段55。两个模型各 31 个张量，全部为有限值；权重仅留服务器。

| 状态 | 从头训练结束 | 加载50次检查点后、恢复更新前 |
|---|---|---|
| 迭代字段 | 50 | 50 |
| 环境global_steps | 1201 | 1 |
| PPO Adam条目 | 25 | 25 |
| 状态/力估计器Adam条目 | 14 | 0 |
| 学习率内部标量 | 1e-05 | 0.001 |
| PPO参数组学习率 | 1e-05 | 1e-05 |

5次恢复更新结束时迭代字段55、global_steps=121。加载和继续更新的程序链通过，但原作者完整训练状态恢复仍有上述缺口，不能称为与不中断训练等价。PPO、网络、保存/加载实现和URDF与官方上游逐字节一致，审计SHA在 `audit.json`；本轮未实施恢复修复。

## 视频与可复核证据

原片：`/data/zyf/unifp/runs/unifp-stage2-20261112-record30-a4/rollout.mp4`，750帧、25fps、30.0秒，分辨率1280×720。SHA256 `93225d08d66bd367382b0134fd52a04708857a67e2a82bedfcca02fac858b80b`。逐帧时钟索引和闭环1500个控制步对应，实际19个DOF、17维策略动作。视频期间记录到2次环境重置，不能把录像可播放作为稳定性或操作成功的认证。

完整原始记录保存在套件各run目录：`launch.json`、`status.json`、`stdout.log`、`source.patch`、有效配置、加载前后状态、TensorBoard/W&B离线日志及检查点。录像目录另有 `recording.json` 和 `frame-index.json`。本报告、机器可读审计及三个抽帧保存在 `/data/zyf/unifp/reports/stage2/final-20261114`；本地只同步轻量报告和本轮指定录像/审查抽帧。

## 结论及下一阶段

最小闭环完成。50次更新只到global_steps=1201，远低于施力门槛192000；不据此声称力跟踪、力估计精度或全身操作能力达标。下一阶段应独立确定完整连续训练的并行规模、预算与定量评测；如需可中断训练，先确认是否修复恢复状态，再作单独对照。本轮不自动扩展到正式长训练、轮足迁移或拔河任务。

## 抽帧审查与本地交付

已检查2、15、29秒的RGB抽帧：机器人全身、机械臂及地形均在画面内，时点之间姿态有变化，未发现黑屏或整机出画问题。机械臂底座区域的装配外观仍需后续核查；本轮保持上游URDF，未修改安装变换、质量或碰撞。抽帧检查不替代完整视频行为审查，也不提供稳定性或力控制性能认证。

本地原片为 `/Users/yu/Data/unifp/review/stage2-20261114/rollout.mp4`，与服务器SHA256一致；同目录三个审查抽帧也逐项校验一致。权重和原始训练日志未下载。本套件ID沿用最初计划日期20261112，实际执行日期为2026-11-14，以各阶段launch元数据和原始日志为准。
