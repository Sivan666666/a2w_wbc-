# 本轮执行命令与来源

工作目录为服务器 `/data/zyf/unifp/code`，环境激活脚本 `bootstrap/activate.sh`。GPU启动完整argv、内部子进程argv、环境、锁及资源快照分别见 suite.json 和每run的launch.json；无隐含默认并行规模。下列为外层完整入口，供复核，不授权重跑。

CPU（源码8c18c7d；退出0；输出cpu-a1.log）：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/verify_resume.py --output /data/zyf/unifp/runs/unifp-resume-fix-20261114/cpu-a1
```

GPU（源码7d7ceff；退出0；输出suite-console.log）：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/run_resume_short.py --suite-id unifp-resume-fix-20261114 --gpu GPU-2c8bfc35-6335-164d-bba2-5c97c3d9cfd0
```

修正报告元数据后的CPU后验读取（不启动GPU；输出gpu-verification-a2.log）：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/verify_resume.py --output /data/zyf/unifp/runs/unifp-resume-fix-20261114/gpu-verification-a2 --gpu-runs /data/zyf/unifp/runs/unifp-resume-fix-20261114-train2-a1 /data/zyf/unifp/runs/unifp-resume-fix-20261114-resume2-a1
```

源码传输：为避开本地已有AGENTS未提交改动，`git clone --no-hardlinks /Users/yu/Data/unifp/code /private/tmp/unifp-resume-source-20261114`，后续 `git -C /private/tmp/unifp-resume-source-20261114 pull --ff-only` 更新已提交内容，再使用：

```sh
python3 /private/tmp/unifp-resume-source-20261114/bootstrap/sync.py upload
```

原同步器记录 `/data/zyf/unifp/reports/source-manifest.json`，最终副本在新冻结包 `environment/source-manifest.json`。该manifest不包含用户本地未提交AGENTS差异；此差异另以local-context保存。

冻结入口（最终交付HEAD；仅复制证据和计算校验）：

```sh
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python bootstrap/freeze_resume_fix.py
```

所有路径在INDEX.json映射到冻结位置；raw中的原路径保持原样以保留来源。冻结校验使用 `sha256sum --quiet -c MANIFEST.sha256`，另比对包外RECEIPT.json的manifest_sha256。冻结后不回写。
