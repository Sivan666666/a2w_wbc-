# 完整执行与来源导航

本地/服务器源码分别/Users/yu/Data/unifp/code、/data/zyf/unifp/code。项目解释器/data/zyf/unifp/envs/unifp/bin/python，Bash中source bootstrap/activate.sh。数值执行提交a407e1b7d946d2c158fdb2770df48ed0f66719e0，源文件SHA清单在raw/suite/setup/source-manifest-execution.json；最终CPU报告提交单列binding.json。

## 准备、取消与恢复

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/verify_eval_metrics.py
/data/zyf/unifp/envs/unifp/bin/python bootstrap/verify_continuation20k.py --stage prepare
python3 bootstrap/continuation20k_resources.py
```

11月15日用户取消时没有GPU训练/新评测，取消状态保留；11月17日“继续”恢复原任务，RESUMED-20261117.json及重新核验记录保留。resource-wait.jsonl记录等待，不放宽显存/利用率准入。11月18日候选出现后由原启动器复查三次采样、PID稳定性、共享UUID锁与锁后状态。原资源查询heartbeat unifp-gpu在实际启动后已删除，未用周期任务跟踪已运行的训练。

## GPU续训

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/run_continuation20k.py --stage train --gpu GPU-1a7cb00e-c467-0a55-749b-b9abfd411a6b
```

内层argv显式4096环境、seed1、--iterations 10000（本次新增数）与完整输入冻结检查点，见suite.json、run/launch.json。UNIFP_AUDIT_GROUP=unifp-cont20k-20261115、UNIFP_AUDIT_BASE_COMMIT=89d8f921cb96f757dead08324c50663507b3b5ad仅变更监控标签；完整环境覆盖记录在attempt.environment_overrides。--max-seconds 0表示用户无墙钟上限，目标仍为20000已完成更新。一次续训退出0，新增10000，无回退重算；GPU子进程12642.363秒，包含初始化/结束。

输入model_10000.pt SHA=cfd9acaec2f894b2b328e681610cf937d88e0b17a843361a901014ad628ab49a，位于旧基线冻结包，路径在suite.initial_model。实际加载前快照与源检查点完整模型/两个Adam/计数/学习率逐项精确比较，raw/suite/restore-load-train-a1.json及对应CPU脚本/日志保留。

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/verify_continuation20k.py --stage training
```

training-verified.json、training-verification.log包含50个检查点SHA、完整状态有限性、计数/累计样本、恢复一致性及最终模型与训练后快照精确一致。

## 20000模型6组推理

第一次候选GPU预筛后变忙，启动器在进程创建前拒绝准入：无子进程、无样本、GPU消耗0，原launcher日志与attempt保留。

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/run_continuation20k.py --stage eval --gpu GPU-2c8bfc35-6335-164d-bba2-5c97c3d9cfd0
/data/zyf/unifp/envs/unifp/bin/python bootstrap/run_continuation20k.py --stage eval --gpu GPU-bc468f98-21a3-4dc8-7b54-a7d907047dc6
```

第二次启动继续未完成范围，原启动器逐组准入，6组均退出0。完整每组命令、UUID、group与attempt见suite.eval_attempts及每run/launch.json：--mode eval --num-envs 64 --seed 1/2/3 --eval-condition noforce/force --eval-seconds 60 --warmup-seconds 5 --max-seconds 0 --tracking swanlab --resume-checkpoint <本轮model_20000.pt>。此接口参数仅传递推理权重，load_optimizer=False；不恢复训练时钟、不训练。UNIFP_EVAL_MODEL_SHA256绑定实际最终模型，UNIFP_EVAL_GROUP标记新监控组。GPU子进程669.688秒。

SwanLab凭证只读项目私密文件、save=False；没有写入源码、命令或交付。每组原始NPZ和权重前后SHA保留。旧模型/旧12组没有重跑。辅助云端脚本最初所用本地临时模板已被系统清理，重建后同步；未改数值定义、未启动额外仿真。

## 云端与CPU汇总

raw/suite/setup/check_cloud_train.py读回训练终点；check_cloud_eval.py逐一读回6组时钟及物理单位末窗口误差，与NPZ重算比较。原始CSV与verification JSON保留在cloud-proof-training-*及cloud-proof-evaluation/。setup/environment-check-20261118.py记录实际解释器、包来源与缓存；CUDA显式隐藏。

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/summarize_continuation20k.py --output /data/zyf/unifp/reports/continuation20k-20261115
/data/zyf/unifp/envs/unifp/bin/python bootstrap/plot_continuation20k.py --output /data/zyf/unifp/reports/continuation20k-20261115
```

新6组全量时序重算一致；旧12组从冻结JSON及其SHA复用，仅读取初始数组核对配对条件，不再推理。对照CSV和图均由保存的物理单位指标生成；44万条训练标量CSV留服务器。

源码通过干净临时克隆调用原bootstrap/sync.py upload，逐文件与Git HEAD核对；本地原有AGENTS未提交改动单列，不混入执行源码。冻结：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/freeze_continuation20k.py --reports /data/zyf/unifp/reports/continuation20k-20261115
```

新包复制新训练/6组时序及旧固定评测完整只读参考包；输入/最终模型、全部检查点、Git历史和执行源码保留服务器。本地轻量。MANIFEST与包外回执绑定，冻结后不回写，交回独立审查，不自动下一阶段。
