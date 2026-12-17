# UniFP 第一阶段环境准备

本目录提供服务器环境复制、CPU/静态检查和显式 GPU 启动工具。阶段一环境准备不运行仿真；阶段二已完成最小 GPU 闭环，见[最新结果](../docs/stage2/final-20261114/RESULTS.md)。新的实验按当轮确认的预算执行。

本阶段保留上游奖励、网络、动作语义、机器人结构、质量/惯量及控制增益，只做路径与依赖的工程兼容修复；轮足迁移及拔河任务按后续任务安排。这些限制仅适用于第一阶段准备，不属于 `AGENTS.md` 的项目通用规范。

## 已固定基线

- 官方仓库：https://github.com/unified-force/UniFP
- 上游提交：`68847a070f88d731058c3d8476929bc3b205f5bd`
- 本地分支：`reproduce/unifp-bootstrap`
- 本地代码：`/Users/yu/Data/unifp/code`
- 服务器代码：`/data/zyf/unifp/code`
- 环境：`/data/zyf/unifp/envs/unifp`

服务器根目录的 `third_party/isaacgym/` 和 `support/blackwell/` 保存兼容组件；`envs/`、`cache/`、`tmp/`、`downloads/`、`runs/` 保存运行数据；`reports/` 保存服务器核验结果。公共软件目录只读。共享 GPU 锁仍使用既有位置，以便与其他项目协调。

## 环境来源与复制

源环境为 `/data/zyf/video2door/.repro/envs/b1z1-blackwell`，Python 3.8.20、Torch 2.3.1+sm120、NumPy 1.23.5。源 Conda 包缓存已缺失，因此使用 `conda-pack==0.8.1` 的 `no-archive`、`dest_prefix` 功能离线复制并重定位；不解算依赖、不重新下载环境、不重新编译 Torch。自编译 Torch 的绝对 RPATH 另用项目专用 `patchelf==0.17.2.4` 重定位，逐文件保留前后哈希。`prepare_environment.py` 拒绝覆盖已有环境，复制前后对源环境、Gym 和支持组件计算 SHA256，排除其他任务可正常写入的缓存。

复制工具通过独立 `--target` 目录安装，未安装到源环境。运行时缺失的 `params-proto==2.13.2` 及其 Python 3.8 兼容依赖仅离线安装到新环境。完整固定版本及 wheel 哈希见 `bootstrap/wheel-manifest.json` 和本地 `docs/bootstrap/`；额外运行依赖固定在 `bootstrap/requirements-training-extra.txt`。不运行上游 `pip install -e .`，避免无关 MuJoCo 安装及 `numpy==1.23` 对既有 1.23.5 的降级。

复制后拆分可能存在的共享硬链接，再移除副本中的旧 editable 注册，使用 `unifp-bootstrap.pth` 绑定新项目和本项目 Gym 副本。旧环境和公共软件不变。保留的上游重建脚本仅作为 `support/blackwell/upstream-recipes/` 中的来源证据，不用于激活或执行。

## CPU 预检

在服务器新 Bash 子进程中运行：

```bash
cd /data/zyf/unifp/code
unset UNIFP_GPU_UUID
source bootstrap/activate.sh
python -B bootstrap/preflight.py
```

默认激活隐藏 CUDA，不探测 Vulkan，不导入 Gym。解释器路径优先使用环境本身的 `bin/`，不能通过工具链 `bin` 目录别名启动 Python。预检检查依赖来源、动态库、URDF 连通性、网格、配置与动作数量；仅用 CPU 加载策略文件，验证动作/价值/估计器输出及权重保存重载。不会导入完整 `legged_gym.envs`、构建 Gym 扩展或初始化 CUDA。

## 源码及报告同步

仅在本地代码目录运行：

```bash
python3 bootstrap/sync.py upload --dry-run
python3 bootstrap/sync.py upload
python3 bootstrap/sync.py reports --dry-run
python3 bootstrap/sync.py reports
```

上传使用 Git 文件清单加显式排除规则，传递本地 Git 历史并核对服务器 HEAD 与逐文件 SHA256。传输不完整的文件仅在已传 Git blob 与预期 SHA256 一致时从该对象恢复，再核对全部文件和工作区；修复名单写入服务器源码清单。正式上传前需提交本地源码变更，并确保服务器工作区干净；不要在两端同时修改。下载只接受固定的小型报告名单，单文件最多 2 MiB、总计最多 8 MiB。默认不下载权重、环境、大日志、视频或 Git bundle。

## 显式 GPU 启动（按当轮授权执行）

新的实验先由用户确定预算；既有已确认预算不重复询问。启动器不隐含指定环境数量、迭代数、seed、GPU 或时长。以下先打印命令，不查询 GPU、不加锁、不创建运行目录；大写项由下一阶段已确认参数替换：

```bash
cd /data/zyf/unifp/code
python3 bootstrap/launch.py \
  --run-id RUN_ID --gpu GPU_UUID \
  --num-envs NUM_ENVS --iterations NUM_UPDATES \
  --seed SEED --max-seconds WALL_SECONDS --dry-run
```

后续执行相同命令时去掉 `--dry-run`。启动器连续三次核验低负载、持共享 UUID 锁并复查，单卡运行；用户2026-11-14允许已有轻量驻留进程。GPU 导入和扩展构建也计入时长预算。超时、新增外部计算进程或原有进程显存增长>16 MiB时，只终止本轮子进程，保留失败证据。按进程SM利用率当前可能不受驱动支持，这些检查不能证明对他人性能完全零影响。日志、有效配置、命令、环境快照和状态保存在 `runs/RUN_ID/`。使用 `--resume-checkpoint /data/zyf/unifp/runs/.../model_N.pt` 显式恢复，不自动选择 latest；`--iterations` 始终表示本轮新增更新次数。

阶段二已验证 `record.py` 的服务器 headless 相机与30秒闭环录像；旧 GUI play 不是默认入口。实际录像范围仍按当轮任务书。

## 证据覆盖与恢复限制

阶段二已验证Gym扩展、CUDA/PhysX、128环境50次更新、实际19个DOF/17维控制及750帧headless录像。加载并继续5次更新可执行，但完整训练状态恢复未通过，不能认定与连续训练等价。上游 `load()` 未恢复环境 `global_steps`，周期检查点的迭代字段更新也需后续核验；恢复启动命令当前只沿用作者的网络/优化器/迭代加载语义，不保证课程或随机状态连续。正式续训前先说明并决定是否修复，不能悄悄更改训练课程。URDF 的固定安装关系只证明静态模型连通，不替代渲染和物理检查。默认施力在 `global_steps > 8000 * 24` 后启用；不能把很短的位置阶段训练视为力控制复现。

参考论文：[UniFP](https://arxiv.org/abs/2505.20829)、[Learning Force Control for Legged Manipulation](https://arxiv.org/abs/2405.01402)、[Video2DoorTraversal](https://arxiv.org/abs/2608.20251)。本轮不引入后两篇的实验管线。

## 启动器的 CPU 验证

`python -B bootstrap/check_launcher.py` 使用模拟的 GPU 清单及真实 CPU 等待子进程，检查 dry-run、不空闲拒绝、锁冲突、正常退出、超时终止、外部进程冲突终止及停止信号清理。不会运行 nvidia-smi 或访问 GPU。结果保存于服务器 `reports/launcher-checks.json`。

## 离线复制的准备命令

在服务器先创建项目目录，将小型 wheels 放入 `downloads/wheels/`，源码放入 `code/`。以下只安装工具到项目目录，不修改源环境。每次复制前须确保目标环境不存在，不能对已完成的工作区重跑初始化：

```bash
export UNIFP_PROJECT=/data/zyf/unifp
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 CONDA_REGISTER_ENVS=false
export PIP_CACHE_DIR="$UNIFP_PROJECT/cache/pip" TMPDIR="$UNIFP_PROJECT/tmp"
export UNIFP_SOURCE_PYTHON=/data/zyf/video2door/.repro/envs/b1z1-blackwell/bin/python
"$UNIFP_SOURCE_PYTHON" -B -m pip install --no-index --no-deps \
  --find-links="$UNIFP_PROJECT/downloads/wheels" \
  --target="$UNIFP_PROJECT/support/pack-tools" conda-pack==0.8.1
"$UNIFP_SOURCE_PYTHON" -B -m pip install --no-index --no-deps \
  --find-links="$UNIFP_PROJECT/downloads/wheels" \
  --target="$UNIFP_PROJECT/support/elf-tools" patchelf==0.17.2.4
PYTHONPATH="$UNIFP_PROJECT/support/pack-tools" \
  "$UNIFP_SOURCE_PYTHON" -B "$UNIFP_PROJECT/code/bootstrap/prepare_environment.py"
"$UNIFP_PROJECT/envs/unifp/bin/python" -B -m pip install --no-index --no-deps \
  --find-links="$UNIFP_PROJECT/downloads/wheels" \
  -r "$UNIFP_PROJECT/code/bootstrap/requirements-training-extra.txt"
```

复制后运行 CPU 预检，再运行 `prepare_environment.py --verify-source` 核对源文件保护。`elf-relocation.json`、`environment-copy.log` 和源文件完整清单留在服务器。
