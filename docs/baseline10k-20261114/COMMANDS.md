# 执行命令与证据入口

服务器工作目录 `/data/zyf/unifp/code`，解释器 `/data/zyf/unifp/envs/unifp/bin/python`；每次在新Bash进程 `source bootstrap/activate.sh`。任务书与用户后续SwanLab指示见 TASK.md。下列命令仅为证据，不授权重跑。

## 安装与登录

```sh
/data/zyf/unifp/envs/unifp/bin/python -m pip list --format=json
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python -m pip install swanlab -c /data/zyf/unifp/runs/unifp-baseline10k-20261114/setup/critical-constraints.txt
/data/zyf/unifp/envs/unifp/bin/python -m pip check
```

安装的SwanLab为0.7.20（Python3.8可用版本），约束文件固定NumPy1.23.5与Torch2.3.1+sm120。安装前后包清单、pip原始日志、登录检查脚本与结果在 `raw/suite/setup/`。凭证通过隐藏输入和SSH标准输入写入服务器项目私密文件，权限600；运行时 `swanlab.login(..., save=False)`。凭证不在命令参数、源码和交付中。保留项目原有W&B离线默认，仅本轮通过写入器适配使用SwanLab云端。

## CPU记录钩子检查

源码4e17757，退出0；真实记录钩子，CPU模拟PhysX与云端SDK，无真实GPU/仿真/网络训练：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/verify_baseline_hooks.py --output /data/zyf/unifp/runs/unifp-baseline10k-20261114/cpu-hooks-a1
```

## GPU训练尝试

实际源码均为 `07874769c890e25ad8f292aa22605e67df601756`，基于用户指定ef13644，仅增加观测记录和SwanLab适配。完整内层argv、资源准入、UUID锁与子进程命令分别在 `raw/suite/suite.json`、每run的launch.json、pid.json和resource-samples.jsonl。原作者配置保留每200次更新的周期检查点。

第一次尝试，从头：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/run_baseline.py --gpu GPU-2c8bfc35-6335-164d-bba2-5c97c3d9cfd0
```

内层明确4096环境、seed=1、10000次新增更新。记录6286次已完成更新后，启动器因新增外部GPU进程让出，退出-15，保留首轮6758.362秒。最新完整检查点6200，SHA见恢复核验JSON；从此处回退86次已记录更新。中断时尚有不能精确计量的局部工作，均包含在墙钟消耗中。

第二次尝试，仅追加3800次：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/run_baseline.py --gpu GPU-c9b25165-aabc-b3ed-d0fc-fbbd2842b772 --resume-checkpoint /data/zyf/unifp/runs/unifp-baseline10k-20261114-train-a1/train/Nov14_23-56-30_unifp-baseline10k-20261114-train-a1/model_6200.pt
```

`--max-seconds 0`仅用于此次明确按更新数约束的基线。用户未给墙钟秒数额度；目标保持检查点已完成数10000，续训没有重新增加10000次。全部尝试累计墙钟和已记录完成工作量在suite.json保留，不继承旧600秒短测预算。两次尝试顺序执行，各仅占一张GPU；第二次按现场低负载检查及UUID锁重新准入。未终止或修改他人进程。

## 恢复、施力和云端核验

以下脚本及其输出都保留在 `raw/suite/`，均由项目环境、显式隐藏CUDA执行，只读取已保存证据：

- `setup/baseline_resume_check.py` → `resume-checkpoint-a2.json`：完整性、有限性及6200计数核验。
- `setup/baseline_load_compare_a2.py` → `resume-load-a2.json`：实际加载前快照与源检查点完整模型、两个优化器及训练状态逐项精确相等，rtol=atol=0。
- `setup/baseline_force_onset.py` → `force-onset-verification.json`：读取门槛附近原始力张量与PhysX apply/simulate返回记录。
- `setup/baseline_cloud_probe.py` / `baseline_cloud_probe_a2.py` → 独立cloud-proof目录：SwanLab API读取本轮实验CSV，保留实际云端可读的曲线。
- `setup/baseline_abort_cloud_a1.py` → `cloud-status-a1.json`：将已中断a1的云端状态从RUNNING改为ABORTED，不改指标历史。原始退出状态仍以启动器记录为准。

## 后处理、冻结与源码传输

源码通过干净本地临时克隆（避免上传用户原有AGENTS未提交差异）及原同步器上传：

```sh
python3 /private/tmp/unifp-resume-source-20261114/bootstrap/sync.py upload
```

实际执行版本的逐文件SHA清单在 `raw/suite/setup/source-manifest-execution.json`；最终报告/工具提交的清单单列于environment，不能将后者当数值执行版本。

CPU后处理：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/summarize_baseline.py --suite /data/zyf/unifp/runs/unifp-baseline10k-20261114 --output /data/zyf/unifp/reports/baseline10k-20261114
/data/zyf/unifp/envs/unifp/bin/python bootstrap/freeze_baseline.py --reports /data/zyf/unifp/reports/baseline10k-20261114
```

输出逐检查点有限性、SHA、恢复一致性、PhysX原始力张量核对、TensorBoard完整标量CSV及训练曲线。曲线区分a1/a2，虚线为8000门槛，点线为6200恢复点；保留回退重算区间。此为训练记录分析，无独立评测或录像。冻结后校验 `sha256sum --quiet -c MANIFEST.sha256`，与包外回执绑定；本地仅轻量覆盖，使用LOCAL_MANIFEST校验。
