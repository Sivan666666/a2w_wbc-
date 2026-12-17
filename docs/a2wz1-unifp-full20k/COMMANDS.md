# 实际命令与证据导航

完整逐作业argv、子进程命令、激活shell、GPU UUID准入快照和逐文件源码SHA保存在各evidence/<run>/launch.json；stdout.log、status.json和result.json记录实际退出。没有使用旧工作区激活脚本。

本地从B2基线创建独立worktree；通过已提交Git bundle在服务器建立独立clone并仅快进更新，未同步覆盖共享code目录。该方式避免旧sync.py固定路径/分支绑定，范围限定为Git跟踪文件，模型/环境/数据不进入源码传输。

正式训练（此前01–06失败/未准入记录保留）：

    cd /data/zyf/unifp/code-unifp-full20k-20261123
    python3 -u bootstrap/full_task_launch.py --run-id a2wz1-unifp-full20k-train-07 --mode train --seed 1 --gpu GPU-1f98f03d-d8d6-01a4-657c-d9d6e7b3e34f --checkpoint /data/zyf/unifp/runs/a2wz1-unifp-full20k-train-06/models/model_0.pt

有界编排在评测独立工作区执行，原文bootstrap/full_task_pipeline.py，原始状态/日志在evidence/a2wz1-unifp-full20k-pipeline.json/.log：

    cd /data/zyf/unifp/code-unifp-full20k-eval-20261123
    python3 -u bootstrap/full_task_pipeline.py

它等待训练结束，依次执行noforce/force×seed1/2/3的--mode eval，以及--mode sequence的一组90秒序列；每次重新通过共享GPU准入，实际GPU由各launch.json绑定，不隐式沿用训练UUID。所有评测checkpoint均指向上述model_20000.pt。7组均首次完成，无评测重试或额外条件。

CPU入口均使用对应独立工作区bootstrap/activate.sh，隐藏CUDA并限制两线程：

    python -B bootstrap/full_task_preflight.py
    python -B bootstrap/full_task_cpu_learner.py /data/zyf/unifp/runs/a2wz1-unifp-full20k-cpu-learner-01
    python -B bootstrap/full_task_force_audit.py /data/zyf/unifp/runs/a2wz1-unifp-full20k-train-07 /data/zyf/unifp/runs/a2wz1-unifp-full20k-force-audit-01
    python -B bootstrap/full_task_analysis.py INPUT_EVAL_RUN OUTPUT_ANALYSIS
    python -B bootstrap/full_task_final_tables.py /data/zyf/unifp/runs/a2wz1-unifp-full20k-final-tables-02
    python -B bootstrap/full_task_report.py /data/zyf/unifp/runs/a2wz1-unifp-full20k-final-report-spec.json /data/zyf/unifp/runs/a2wz1-unifp-full20k-final-report-02

analysis的七个实际输入/输出路径由pipeline.json的evaluations和analyses逐项给出；最终表格与图表采用版本02，版本01保留。合成分析检查01–05在analysis-cpu目录，不能计为机器人评测。200/10000/20000检查点CPU核验JSON、环境实际模块/库SHA和仿真器声明版本记录单列在evidence根目录。

录像核验使用项目已安装imageio-ffmpeg，完整解码并抽取QA帧；原文在evidence/a2wz1-unifp-full20k-video-qa-01/qa.py。仅对既有视频操作，没有重跑仿真。

冻结脚本、精确冻结命令和源码状态保存在source/及INDEX。源bundle与大日志/模型/NPZ留服务器，本地按LOCAL_MATERIALS.json下载必要报告/索引/图表及唯一90秒视频。历史数据重复副本只做核验，未获删除授权、未执行清理。
