# 命令与证据入口

运行源码位于服务器 `code-unifp-rand10k-20261124`，执行提交 `13c7f89`；报告工作区为 `code-unifp-rand10k-report-20261124`。主代码目录及上轮冻结证据保持不变。每次 GPU 作业完整 argv、激活 shell、源码逐文件 SHA、GPU UUID、准入快照及输入模型 SHA 由 launch.json 绑定，资源监控由 resource.jsonl 保存。

有界编排：

```sh
cd /data/zyf/unifp/code-unifp-rand10k-20261124
python3 -u bootstrap/rand10k_pipeline.py
```

训练入口由编排按资源准入选取 GPU 后调用 full_task_launch.py，实际首个 run 为 a2wz1-physical-rand10k-train-a01。训练完成后依次 M2000/4000/6000/8000/10000×noforce/force×seed1，再 M10000×noforce/force×seed2/3，最后 sequence90；全部实际命令在 pipeline.json 及对应 launch.json。评测不会修改模型，不新增对照训练。

CPU检查/分析使用对应工作区 bootstrap/activate.sh，显式隐藏 CUDA，线程数2：rand10k_preflight.py（配置和合成属性检查）；full_task_analysis.py（各组原始时序复算）；full_task_force_audit.py（实际施力课程与力偏移核验）；rand10k_completion_audit.py（预算、五模型及实际分布）；full_task_report.py（训练账本）；rand10k_report.py（检查点与旧系统比较）；rand10k_contact_tables.py（轮载荷、几何与事件窗口）。具体输出和命令由新交付索引及命令记录绑定。离线分析不构成额外机器人评测。

源码传输用已提交 Git bundle 和独立路径，核对 HEAD、工作区与逐文件 SHA。同步中曾遇到网络访问限制/连接关闭，随后使用 SSH 完成快进并校验，未更改训练源码或重启训练。

用户明确授权后，仅删除 `runs/a2wz1-distill-train-01` 已核验重复目录；保留 `deliveries/a2wz1-distill-20261122`，前后空间与1031文件核验依据见 storage-cleanup-01 的操作回执。未删除本轮数据、其他运行或冻结包。

最终运行时配置/施力核验和冻结命令（只读取既有数值数据）：

```sh
cd /data/zyf/unifp/code-unifp-rand10k-report-20261124
source bootstrap/activate.sh
/data/zyf/unifp/envs/unifp/bin/python -B bootstrap/rand10k_runtime_audit.py /data/zyf/unifp/runs/a2wz1-physical-rand10k-runtime-contract-audit-01
/data/zyf/unifp/envs/unifp/bin/python -B bootstrap/rand10k_freeze.py a2wz1-physical-rand10k-20261124
```

runtime-contract-audit-01从全部15组原始NPZ确认各无施力条件外力/力指令为零、各施力条件非零、底盘通道为零、固定序列前45秒零力且后半实际非零，并核对实际训练recipe仅有批准差异及命名/预算元数据差异。六个后处理脚本的完整激活shell、输入/输出参数、起止时间和退出码在postprocess.json；各组初次raw分析命令在pipeline源码及pipeline.json。视频检查仅完整解码已有文件和抽帧，没有重跑录像。

冻结目录为新建且拒绝覆盖，完整复制当前run证据及原始日志；先核验指定模型与保存账本，再产生MANIFEST和包外回执。本地导出严格按LOCAL_MATERIALS显式名单，权重和原始NPZ/JSONL不下载。服务器完整manifest和本地稀疏文件校验结果置于包外，避免回写冻结包。
