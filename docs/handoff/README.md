# UniFP → A2W+Z1 项目交接入口（`main` 分支）

- **更新日期**：2026-12-08
- **当前阶段**：已完成 **Stage 1（`TurnParity M10K`）→ Stage 2（`Force Compliance 10K`）→ Stage 2.1（`Force-Polish 5K`, 最稳 `≤40 N` 基线）→ Stage 2.2（`Conditioned Pose + 100 N 10K`, 已合入 `main`）**。
- **新接手必读（按顺序）**：
  1. 仓库长期规范：[../../AGENTS.md](../../AGENTS.md)（本地根工作区另见外层 `GEMINI.md`）
  2. **项目演化总结与完整复现流程**：[../A2WZ1_UNIFP_SUMMARY_AND_REPRO_GUIDE.md](../A2WZ1_UNIFP_SUMMARY_AND_REPRO_GUIDE.md)
  3. **当前精度瓶颈诊断、WBC 经验借鉴与双对话接手指南**：[../A2WZ1_PRECISION_DIAGNOSIS_AND_ROADMAP.md](../A2WZ1_PRECISION_DIAGNOSIS_AND_ROADMAP.md)
- **不可篡改评测口径**：[../../bootstrap/eval_metrics.py](../../bootstrap/eval_metrics.py)（全流程严禁修改）。
- **服务器唯一大产物与环境目录**：`/data/zyf/unifp`（解释器 `/data/zyf/unifp/envs/unifp/bin/python`，统一通过 `source bootstrap/activate.sh` 激活）。

---

## 历史背景归档（早期 `a2wz1-unifp-full20k` 阶段，2026-11-24）
> 以下仅保留为早期分支试错的历史溯源背景，**不代表当前 `main` 主线状态**。

本分支完成了UniFP原任务到A2W+Z1的实现、20000次训练和7组评测，**当前策略不建议直接采用，独立审查待用户转交**。不得用历史B2/名义A2W阶段描述代替本轮结果。

先读根目录AGENTS.md，再读[本轮报告](../a2wz1-unifp-full20k/REPORT.md)、[迁移差异](../a2wz1-unifp-full20k/DIFFERENCES.md)、[契约](../a2wz1-unifp-full20k/CONTRACT.md)及[执行状态](../a2wz1-unifp-full20k/RUNNING.md)。

服务器完整冻结交付：`/data/zyf/unifp/deliveries/a2wz1-unifp-full20k-20261124`；本地轻量交付：`/Users/yu/Data/unifp/deliveries/a2wz1-unifp-full20k-20261124`。实际提交、差异、模型/数据SHA和覆盖范围以INDEX、MANIFEST及包外receipt为准。冻结后不回写，修订另建交付。

原共享code工作区未被本分支覆盖。旧复现教程[REPRODUCTION_GUIDE.md](../REPRODUCTION_GUIDE.md)保留为历史背景，不能将其中“迁移尚未开始”视为本轮当前状态。旧启动失败交付仍只读保留，后续用户允许工程修复继续的谱系见本轮CONTINUATION。
