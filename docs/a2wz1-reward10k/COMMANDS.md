# 完整入口与实际命令
本轮训练/评测源码8ef5c29786f6e9d049379f433f263e897e93f2eb，独立目录/data/zyf/unifp/code-unifp-reward10k-20261124。所有实际子进程命令、环境根、源码逐文件SHA、GPU UUID/准入与锁记录保留每run的launch.json及resource.jsonl。报告工作区独立，不回写运行源码。

```bash
python3 -B bootstrap/sync.py isolated-upload --remote-code /data/zyf/unifp/code-unifp-reward10k-20261124 --branch experiment/a2wz1-reward10k
cd /data/zyf/unifp/code-unifp-reward10k-20261124
source bootstrap/activate.sh
python -B bootstrap/reward10k_preflight.py /data/zyf/unifp/runs/a2wz1-reward10k-cpu-01
```
编排使用python subprocess.Popen启动：python3 -u /data/zyf/unifp/code-unifp-reward10k-20261124/bootstrap/reward10k_pipeline.py，cwd为该独立目录，stdin=DEVNULL、start_new_session=True、stdout/stderr=/data/zyf/unifp/runs/a2wz1-reward10k-pipeline.log。编排精确列出训练与15组评测，所有子命令以argv记录在pipeline.json和launch.json。无resume参数，未载入任何历史模型。

后续CPU分析、报告及冻结命令由postprocess.json与冻结INDEX绑定；完整原始输出保留runs。

离线整理在/data/zyf/unifp/code-unifp-reward10k-report-20261124执行，source bootstrap/activate.sh（CUDA隐藏）后：
```bash
python -B bootstrap/reward10k_initial_audit.py /data/zyf/unifp/runs/a2wz1-reward10k-train-a01 /data/zyf/unifp/runs/a2wz1-reward10k-initial-network-check.json
python -B bootstrap/reward10k_formula_audit.py /data/zyf/unifp/runs/a2wz1-reward10k-train-a01 /data/zyf/unifp/runs/a2wz1-reward10k-reward-formula-early-01
python -B bootstrap/reward10k_formula_audit.py /data/zyf/unifp/runs/a2wz1-reward10k-train-a01 /data/zyf/unifp/runs/a2wz1-reward10k-reward-formula-mid-01
python -B bootstrap/reward10k_environment.py /data/zyf/unifp/runs/a2wz1-reward10k-environment.json
python -B bootstrap/reward10k_posture_compare.py /data/zyf/unifp/runs/a2wz1-reward10k-posture-01
python -B bootstrap/reward10k_draft_report.py /data/zyf/unifp/runs/a2wz1-reward10k-report-draft-01
python -B bootstrap/reward10k_freeze.py a2wz1-reward10k-20261125
```
postprocess由python3 -u bootstrap/reward10k_postprocess.py独立启动，只等待已批准编排完成后运行CPU工具；八条完整分析命令、开始/结束及退出码在runs/a2wz1-reward10k-postprocess.json。early/mid审计分别读取首200/4000更新已有抽样，不新增rollout。所有stdout/错误日志保留。

本地轻量导出（仅冻结LOCAL_MATERIALS显式名单、校验清单、回执与已请求录像）：
```bash
python3 -B bootstrap/reward10k_export.py a2wz1-reward10k-20261125
```
