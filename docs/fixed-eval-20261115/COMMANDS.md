# 命令与证据入口

本轮仅固定策略推理，无训练、录像或额外组。服务器目录/data/zyf/unifp/code，项目解释器/data/zyf/unifp/envs/unifp/bin/python。运行前source bootstrap/activate.sh；实际评测提交01e1ea05b97ab3853b8b0f3e0b79628b095c036c。最终CPU工具/报告提交另见binding.json，不当作评测执行提交。

## CPU度量验证

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/verify_eval_metrics.py
```

输出raw/suite/cpu-metrics.json和cpu-metrics.log。解析90度yaw、非均匀刚度的N→m偏移、0.01反缩放、零样本桶、预热和终止帧保留，退出0。

## 12组GPU推理

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/run_fixed_evaluation.py --gpu GPU-c9b25165-aabc-b3ed-d0fc-fbbd2842b772
```

每组完整内层argv见raw/suite/suite.json的attempts和对应run/launch.json。固定参数：--mode eval --num-envs 64 --seed 1/2/3 --eval-condition noforce/force --eval-seconds 60 --warmup-seconds 5 --max-seconds 0 --tracking swanlab --resume-checkpoint <上一轮冻结模型路径>。这里resume-checkpoint只用于原接口传递固定模型，load_optimizer=False，不恢复训练状态或自动决定施力条件。

--max-seconds 0表示用户明确无墙钟上限；子进程仍由3000步/60秒约束，并保留原共享GPU准入/锁/竞争让出与数值停止。全部12组、12次尝试正常退出，无补跑；累计1339.026 GPU子进程秒数，含初始化与结束。

checkpoint路径位于/data/zyf/unifp/deliveries/unifp-baseline10k-20261114/raw/runs/unifp-baseline10k-20261114-train-a2/train/Nov15_01-51-57_unifp-baseline10k-20261114-train-a2/，文件model_8000.pt与model_10000.pt。新包inputs/models复制同SHA原件，旧包只读。

## CPU原始重算与导出

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/summarize_fixed_evaluation.py --suite /data/zyf/unifp/runs/unifp-fixed-eval-20261115 --output /data/zyf/unifp/reports/fixed-eval-20261115
/data/zyf/unifp/envs/unifp/bin/python bootstrap/export_eval_primary.py --reports /data/zyf/unifp/reports/fixed-eval-20261115
```

postprocess-a1.log保留原始重算输出。全量每步NPZ重算与每组metrics.json一致；指标定义、单位与时序见PROTOCOL.md。初始数组配对及物理分量差异在initialization-pairs.json和initial-physics-diagnostics.json，均无追加仿真。差异诊断脚本在raw/suite/setup/fixed_eval_initial_diagnostics.py。

## SwanLab与环境

每组使用已安装的SwanLab0.7.20，云端group=unifp-fixed-eval-20261115。凭证从项目私密目录读取，save=False，未写入命令或交付。raw/suite/setup/fixed_eval_cloud_verify.py逐一读取12个FINISHED实验的CSV，并将3000步终点及牛顿单位末窗口力误差与NPZ重算比较；输出cloud-monitoring.json及cloud-proof/*.csv。fresh环境来源脚本和输出在raw/suite/setup，显式隐藏CUDA；本轮未安装新包或变更环境。

## 同步与冻结

本地已有AGENTS未提交修改保留，使用干净临时源码克隆调用原同步器：

```sh
python3 /private/tmp/unifp-resume-source-20261114/bootstrap/sync.py upload
```

raw/suite/setup/source-manifest-execution.json绑定实际01e1ea0源码；最终源清单在environment中。冻结：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/freeze_fixed_evaluation.py --reports /data/zyf/unifp/reports/fixed-eval-20261115
```

新包逐文件MANIFEST.sha256、包外RECEIPT.json绑定。服务器保留全量时序、失败记录、模型、日志、SwanLab备份和Git历史，本地仅必要报告/图/CSV/索引/清单。冻结后不回写，完成后不再运行仿真。
