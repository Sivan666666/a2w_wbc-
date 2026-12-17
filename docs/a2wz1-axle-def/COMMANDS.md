# 实际命令与工作区

执行提交 210b34c417336bb22513b8009e04818866b6956d。服务器执行目录为 /data/zyf/unifp/code-unifp-axle-def-20261126，报告和离线复算目录为 /data/zyf/unifp/code-unifp-axle-def-report-20261126。

CPU 预检先执行 source bootstrap/activate.sh，再运行 /data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_preflight.py /data/zyf/unifp/runs/a2wz1-axle-def-cpu-01。预检原始输出与结果分开保留。

热启动编排各以 /usr/bin/python3 -B -u bootstrap/support10k_pipeline.py 加 D、E 或 F 启动。使用 subprocess.Popen、独立进程会话、DEVNULL 输入及独立 stdout/stderr 日志。进程 ID、cwd、提交和绝对 argv 见 a2wz1-axle-def-pipeline-launch.json。各训练和评测实际命令、解释器、源码文件哈希、GPU UUID、锁前三次快照、锁后复查和资源监控见各自 launch.json、外部准入和资源文件。

报告区激活项目环境后运行 /data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_watch.py。完整分析命令与退出状态在 watch-launch.json、analysis-watcher.json 和各套 CPU 分析目录。只读复用父交付 B 的原始评测。

服务器报告工作区激活项目环境后执行 /data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_freeze.py a2wz1-axle-def-20261126 a2wz1-axle-def-comparison-01。本地使用 python3 -B bootstrap/reward10k_export.py a2wz1-axle-def-20261126 导出轻量报告和三段录像。
