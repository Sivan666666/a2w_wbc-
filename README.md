> **A2W+Z1 × UniFP 主线开发仓（更新：2026-12-08，`main` 分支）**：已基于 `a2w_wbc-` 与 `UniFP` 完成 **Stage 1（轮足转向基座）→ Stage 2（无传感器力估计与导纳）→ Stage 2.1（`≤40 N` 最稳健基线，384 回合 0 摔倒）→ Stage 2.2（条件化姿态 + `100 N` 量程扩展）** 全流程闭环并合并至 `main`。
> 新接手本项目的 Agent 与开发者请依次阅读：[项目协作规范](AGENTS.md)、[交接入口](docs/handoff/README.md)、[**项目演化总结与完整复现指南**](docs/A2WZ1_UNIFP_SUMMARY_AND_REPRO_GUIDE.md)、[**精度瓶颈诊断与下一步路线图**](docs/A2WZ1_PRECISION_DIAGNOSIS_AND_ROADMAP.md)。
> 服务器环境（`/data/zyf/unifp/envs/unifp/bin/python`）与大产物（权重/日志/原始评测时序）位于 `/data/zyf/unifp`，训练与评测统一通过 `source bootstrap/activate.sh` 启动。下方为原论文 UniFP 上游说明。

---

# UniFP - Unified Force and Position Control


<div align="center">
Conference on Robot Learning (CoRL) 2025 Best paper

[[Website]](https://unified-force.github.io/)
[[Arxiv]](https://arxiv.org/pdf/2505.20829)
[[Oral Talk]](https://youtu.be/9lzFVQoc4Do?t=2652)

<p align="center">
    <img src="docs/teaser.jpg" height=400px"> &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;
</p>

[![IsaacGym](https://img.shields.io/badge/IsaacGym-Preview4-b.svg)](https://developer.nvidia.com/isaac-gym)
[![Python](https://img.shields.io/badge/python-3.8-blue.svg)](https://docs.python.org/3/whatsnew/3.8.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/20.04/)

</div>

## Overview

This project implements a reinforcement learning-based whole body control framework for B2Z1 robots, supporting unified policy learning for both position and force control. The framework uses Isaac Gym for simulation training and supports deployment from simulation to real robots.

**Key Features**:
- Support for B2Z1 robot whole body control
- Unified policy learning for position and force control
- Reinforcement learning training based on PPO algorithm
- Support for multiple robot configurations (B2Z1, G1, etc.)
- Complete simulation-to-real deployment pipeline

## TODO
- [x] Release UniFP training pipeline
- [ ] Release sim2real with ROS2
- [ ] Release sim2sim in MuJoCo
- [ ] Release imitation learing data collection pipeline

## Installation

### System Requirements
- Ubuntu 20.04/22.04
- Python 3.8
- CUDA 11.2+
- Isaac Gym Preview 4 (requires NVIDIA developer account)

### Installation Steps

1. **Clone this project**
   ```bash
   git clone https://github.com/deathpoker/UniFP.git
   cd UniFP
   ```

2. **Set up the environment**
   ```bash
   conda create -n unifp python=3.8 
   # isaacgym requires python <=3.8
   conda activate unifp
   # Download the Isaac Gym binaries from https://developer.nvidia.com/isaac-gym 
   wget https://developer.nvidia.com/isaac-gym-preview-4
   tar -xvzf isaac-gym-preview-4
   
   cd isaacgym/python && pip install -e .
   ```
    For libpython error:
    - Set LD_LIBRARY_PATH:
        ```bash
        export LD_LIBRARY_PATH=</path/to/conda/envs/your_env/lib>:$LD_LIBRARY_PATH
        ```

3. **Install Python dependencies**
   ```bash
   # Install PyTorch
   conda install pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 pytorch-cuda=12.1 -c pytorch -c nvidia
   
   # Install other dependencies
   pip install numpy matplotlib wandb
   ```


## Usage

### Policy Training

#### B2Z1 Position-Force Control Training
```bash
cd legged_gym/scripts
python train_b2z1posforce.py --task=b2z1_pos_force --headless
```

### Policy Evaluation and Testing

#### Run Trained Policies
```bash
# B2Z1 position-force control testing
python play_b2z1posforce.py --task=b2z1_pos_force --load_run=<run_name>
```

### Parameter Configuration

#### Training Parameters
- `--task`: Task name (b2z1_pos_force, b2z1_force_realrobot, h1, g1_humanoidgym, etc.)
- `--headless`: Run in headless mode
- `--num_envs`: Number of parallel environments
- `--max_iterations`: Maximum training iterations

#### Environment Parameters
- `--flat_terrain`: Use flat terrain
- `--physics_engine`: Physics engine (physx)
- `--sim_device`: Simulation device (cuda:0)


### Core Components

- **Environment Configuration** (`legged_gym/envs/b2/b2z1_pos_force_config.py`)
  - Robot initial state configuration
  - Reward function parameters
  - Observation space definition
  - Action space definition

- **Environment Implementation** (`legged_gym/envs/b2/legged_robot_b2z1_pos_force.py`)
  - Simulation environment logic
  - Reward calculation
  - Observation space construction
  - Action execution

- **Training Algorithm** (`legged_gym/b2_gym_learn/ppo_cse_pf/`)
  - PPO algorithm implementation
  - Policy network structure
  - Value network structure

- **Task Registration** (`legged_gym/utils/task_registry_b2z1posforce.py`)
  - Task registration management
  - Environment creation
  - Trainer creation

