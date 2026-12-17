# 实际命令与工作区

执行提交 13cf3fddff4f27ebeea5f680202229a0698bfc10。服务器执行目录为 /data/zyf/unifp/code-unifp-stance-abc-20261125。报告和 CPU 复算在独立目录 /data/zyf/unifp/code-unifp-stance-abc-report-20261125。

CPU 预检先执行 source bootstrap/activate.sh，然后运行 /data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_preflight.py /data/zyf/unifp/runs/a2wz1-stance-abc-cpu-01。输出与退出状态保留在 CPU run 与同名原始日志。

三套编排各以 /usr/bin/python3 -B -u bootstrap/support10k_pipeline.py 加 A、B 或 C 启动。服务端使用 subprocess.Popen 启动独立进程会话，stdin 为 DEVNULL，stdout 和 stderr 重定向到各臂日志。绝对 argv、进程 ID、cwd 与提交由 a2wz1-stance-abc-pipeline-launch.json 绑定。每次训练或评测的实际 launcher 参数、解释器、源码映射、checkpoint SHA、GPU UUID、锁前三次快照、锁后复查与资源监控在对应 run 的 launch.json、准入和资源文件。

报告工作区激活独立项目环境后运行 /data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_watch.py。启动证据、各方案离线分析指令与退出状态在 watch-launch.json、analysis-watcher.json 和每套分析目录。评测原始数据和旧对照仅由离线工具读取。

冻结在服务器报告工作区激活项目环境后执行 /data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_freeze.py a2wz1-stance-abc-20261125 a2wz1-stance-abc-comparison-01。本地使用 python3 -B bootstrap/reward10k_export.py a2wz1-stance-abc-20261125 按轻量清单导出报告和三段录像。
