# UniFP 第一阶段准备报告

生成时间：2026-11-11T15:34:59+08:00（Asia/Shanghai）。

**状态：环境准备完成，GPU 运行兼容性尚未验证。** 本轮未启动 Isaac Gym、仿真、GPU 测试、强化学习训练或录像；CPU 网络核验没有执行优化器更新。

## 代码及工作区

- 官方来源：https://github.com/unified-force/UniFP
- 上游基线：`68847a070f88d731058c3d8476929bc3b205f5bd`。
- 验收源码版本：`a48237d57c6473d79839f8aec62480bd7affef1d`，分支 `reproduce/unifp-bootstrap`。后续提交归档报告或维护同步工具，不改变控制算法；最终服务器 HEAD 与逐文件校验记录以服务器 `reports/source-manifest.json` 为准。
- 本地：`/Users/yu/Data/unifp/code`；服务器：`pro5000:/data/zyf/unifp/code`。
- 服务器项目根：`/data/zyf/unifp`。环境、Gym、支持组件、下载包、缓存、临时文件及运行证据均留在该目录。共享 GPU 锁是唯一指定的外部协调设施，不保存项目数据。
- 本轮未推送远程 Git 仓库，未清理历史项目，未修改 `/data/sources` 公共软件。

## 环境复用与兼容修复

| 组件 | 实际版本/来源 |
|---|---|
| Python | 3.8.20，离线复制自既有 Gym 环境 |
| Torch | 2.3.1+sm120，既有 Blackwell 构建；未升级或重新编译 |
| NumPy | 1.23.5 |
| Isaac Gym | 复制既有 Gym 安装；包元数据 1.0rc3；随附发布说明首节 1.0.preview4，setup.py 标为 1.0.preview3 |
| params-proto | 2.13.2，仅安装到 UniFP 新环境 |
| 环境目录 | `/data/zyf/unifp/envs/unifp` |
| Gym 目录 | `/data/zyf/unifp/third_party/isaacgym` |
| Blackwell 支持 | `/data/zyf/unifp/support/blackwell` |

原环境的 Conda 包缓存已不存在，未重新下载或重解算整个环境。使用项目目录内的 `conda-pack==0.8.1` 以 `no-archive` 和 `dest_prefix` 离线复制；对可能共用的硬链接进行拆分，最终可写普通文件共享硬链接数为 0。替换旧 editable 绑定，并重定向 CUDA 工具链链接、Vulkan 配置和全部运行缓存。

CPU 验收发现两项重定位问题并修复：Python 须从新环境本身的 `bin/` 启动，避免经工具链目录别名回落旧前缀；定制 Torch 的 ELF 库搜索路径仍包含旧环境绝对路径，已用项目专用 `patchelf==0.17.2.4` 修改副本中的 15 个 ELF 文件。只改 RPATH/RUNPATH，逐文件前后 SHA256 在 `elf-relocation.json`，没有重编译或修改算法。

未运行上游 `pip install -e .`，避免安装非本阶段需要的 MuJoCo，以及将 NumPy 1.23.5 降为上游 setup.py 指定的 1.23.0。运行必需的额外依赖通过小型离线 wheels 安装，固定版本见 `bootstrap/requirements-training-extra.txt`，来源包 SHA256 见 `bootstrap/wheel-manifest.json`。下载的 setuptools wheel 未用于升级环境。

源环境、原 Gym 和 Blackwell 支持组件共 49,827 个文件/链接经前后 SHA256 核对，均未变化。共享任务可写缓存未纳入保护快照。完整原始清单保留在服务器 `reports/source-inputs-before.json`，SHA256 为 `f994139f9ca4c8eb77f3b5f1e74ef972ca5322108f2f3b6ffacc2f1ab55fa2de`。

## 源码改动与检查结果

上游 `legged_gym/` 下唯一改动是将 B2+Z1 URDF 配置改为以 `LEGGED_GYM_ROOT_DIR` 展开的绝对路径。奖励、网络、URDF、关节定义、动力学参数和控制增益均保持上游内容。新增 `AGENTS.md`、Git/传输规则及 `bootstrap/` 工具。

- URDF：47 个 link，单一根 `base_link`，树连通；22 个实际网格引用全部存在。机械臂通过 `base_static_joint` 从 `base_link` 连接 `link00`，安装位置 `[0.2, 0, 0.225]`。这只能证明静态连接，尚未做渲染/物理验证。
- 动作映射：19 个活动关节，策略输出 17 维。上游代码对末尾 `z1_wrist_rotate` 和 `z1_jointGripper` 单独做 PD 保持；不是新增的动作删减。实际 Gym DOF 枚举顺序仍待 GPU 阶段核对。
- CPU 策略：观测 2336 = 32 × 73，特权观测 447 = 3 × 149，估计输出 12。批量 2 的动作、价值和估计输出分别为 `[2,17]`、`[2,1]`、`[2,12]`，均为有限值；权重保存重载后推理结果一致。
- 隔离检查：包来源均指向 UniFP 根目录；无指向旧项目的活动 `.pth` 或运行软链接。Gym 主绑定、Vulkan 过滤库及 Torch CUDA 库的 `ldd` 无缺失依赖，也不再解析到旧项目目录。检查未加载 Gym、未初始化 CUDA。
- 依赖检查：`pip check` 返回 `No broken requirements found.`。
- 启动工具：7 项 CPU 模拟检查全部通过（dry-run, occupied, locked, success, timeout, conflict, signal）。GPU 清单均为模拟，子进程仅执行 CPU 等待；没有调用真实 GPU 查询或启动 GPU 进程。
- `.gitignore` 已核对可排除日志、环境、缓存、权重、视频与下载包，同时保留 URDF/DAE 和小型报告。上传使用显式 Git 文件清单及排除规则，下载使用小型报告名单。

## 已执行命令与复核入口

以下服务器命令实际执行过：

```bash
cd /data/zyf/unifp/code
unset UNIFP_GPU_UUID
source bootstrap/activate.sh
python -B bootstrap/preflight.py
python -B bootstrap/check_launcher.py
/usr/bin/python3 -B bootstrap/prepare_environment.py --verify-source
python -B -m pip check
```

离线环境复制和安装的完整复用命令见 `bootstrap/README.md`。本地同步命令为 `python3 bootstrap/sync.py upload`；每次上传均校验服务器 HEAD 和逐文件 SHA256。

服务器原始证据：`reports/environment-copy.log`、`environment-copy.json`、`hardlink-isolation.log`、`source-inputs-before.json`、`source-protection.json`、`elf-relocation.json`、`preflight.log`、`preflight.json`、`launcher-checks.json`、`pip-check.txt`、`environment.json`、`dependency-lock.txt`、`source-manifest.json`。本地仅同步明确列出的小型报告，不下载环境、权重、原始大清单或运行日志。

## 后续阶段与已知限制

GPU 内核执行、Gym 扩展构建、PhysX、Vulkan 渲染、实际 DOF 顺序、闭环训练及断点恢复均未验证。先由用户确认短测的环境数量、更新次数、GPU 时长与录像范围，再用 `bootstrap/launch.py` 显式填写参数；本轮没有默认选择正式训练预算。当前未生成策略训练 checkpoint。

作者配置在 `global_steps > 8000 × 24` 后才启用施力，短测不能代表力控制能力。静态检查还发现上游恢复函数只恢复网络、优化器和迭代字段，没有恢复环境 `global_steps`；周期 checkpoint 的迭代字段更新也需在后续恢复测试中核对。本轮不改变这些上游训练语义，后续训练前应单独说明并决定是否修复。

未包装未经验证的服务器录像或 GUI play 流程；下一阶段确认可视化要求后再实现。当前不开展轮足迁移、拔河、模仿学习、基线消融或实机实验。
