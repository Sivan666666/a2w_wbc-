# 运行入口与原始命令

基线交付 a2wz1-reward10k-20261125，冻结提交 5b1f26819ece869981d14d06716ae0e7846020f4。运行提交 7381fc23b9a6c79d2f90341a73d23ea37458b74c。训练、评测和离线报告各使用独立 run，报告工作区独立。以下目录均位于服务器项目根。

```sh
cd /data/zyf/unifp/code-unifp-support10k-20261125
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python -u -B bootstrap/support10k_preflight.py /data/zyf/unifp/runs/a2wz1-support10k-cpu-01
```

编排由服务器 `subprocess.Popen` 在独立会话启动，cwd 为执行目录，标准输入为 DEVNULL，合并的标准输出和标准错误重定向到 `a2wz1-support10k-pipeline.stdout.log`。实际 argv 为 `/usr/bin/python3 -B -u /data/zyf/unifp/code-unifp-support10k-20261125/bootstrap/support10k_pipeline.py`。PID、cwd、提交及命令见 `a2wz1-support10k-pipeline-launch.json`。各 run 的 launcher、子进程完整 argv、解释器、路径、GPU 锁和源文件 SHA 见 `launch.json`、`effective-config.json`、`resource.jsonl` 及同名外部准入记录。

离线分析和冻结使用 `code-unifp-support10k-report-20261125`，通过相同项目激活脚本保留 CUDA 隐藏。离线汇总使用 `bootstrap/support10k_analysis.py`，内部的原始评测重算及录像 QA 命令逐次保存于 `analysis-commands.json`。

离线监听的完整启动 argv 与 SHA 绑定在 `a2wz1-support10k-watch-launch.json`。运行结果与命令顺序由 `a2wz1-support10k-analysis-watcher.json` 记录。补充的运行契约核对使用以下入口。

```sh
cd /data/zyf/unifp/code-unifp-support10k-report-20261125
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_runtime_audit.py /data/zyf/unifp/runs/a2wz1-support10k-runtime-audit-02
/data/zyf/unifp/envs/unifp/bin/python -B -u bootstrap/support10k_freeze.py a2wz1-support10k-20261125 a2wz1-support10k-analysis-01
```

本地轻量包通过 `python3 -B bootstrap/reward10k_export.py a2wz1-support10k-20261125` 下载。冻结 MANIFEST 逐文件校验，外部回执绑定索引与清单。
