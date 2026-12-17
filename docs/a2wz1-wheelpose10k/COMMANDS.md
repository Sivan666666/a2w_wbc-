# 实际执行入口

父交付 a2wz1-support10k-20261125，提交 10f8e6b58185ec7c34bab6a3a6879c837dedf8ef；执行提交 8dc3d78a082d50f8c9a86f9f8347973325a3aeb1。服务器执行目录和离线报告目录分别为 `/data/zyf/unifp/code-unifp-wheelpose10k-20261125` 和 `/data/zyf/unifp/code-unifp-wheelpose10k-report-20261125`。

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_preflight.py /data/zyf/unifp/runs/a2wz1-wheelpose10k-cpu-01
/usr/bin/python3 -B -u /data/zyf/unifp/code-unifp-wheelpose10k-20261125/bootstrap/support10k_pipeline.py
```

编排进程由服务器 `subprocess.Popen` 在独立会话启动，标准输入为 DEVNULL，合并标准输出和标准错误重定向至独立编排日志。完整 argv、cwd、提交和 PID 在 `a2wz1-wheelpose10k-pipeline-launch.json`。各训练、评测和录像 run 的实际命令、锁后资源快照、环境路径及逐源文件哈希见各自 `launch.json`、`effective-config.json`、`resource.jsonl` 及外部准入记录。

`bootstrap/support10k_watch.py` 在独立报告工作区和隐藏 CUDA 的项目环境启动。其完整命令见 `a2wz1-wheelpose10k-watch-launch.json`。结束后依次离线复算原始数据、整理表格和核对运行契约，命令与退出状态见 `a2wz1-wheelpose10k-analysis-watcher.json` 和分析目录的 `analysis-commands.json`。

冻结与轻量导出使用以下入口。完整服务器包保留运行命令、原始日志、状态、权重、录像、来源、冻结回执和逐文件 MANIFEST。旧交付仅在分析阶段读取。

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_freeze.py a2wz1-wheelpose10k-20261125 a2wz1-wheelpose10k-analysis-01
python3 -B bootstrap/reward10k_export.py a2wz1-wheelpose10k-20261125
```
