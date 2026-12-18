# Stage 4.2 Evaluated Best Checkpoint

- **File**: `checkpoints/stage4p2_arm_buzz_polish_model_final.pt`
- **Model**: `Stage4.2-ArmBuzzPolish M2.5K+E1K Final`
- **Size**: `16,824,025 B` (~16.04 MiB)
- **SHA256**: `9486aec471377568f1b55a44c591a886f973a2ba47166e86d7d95a4cdd0e2e03`
- **Task / Config**: `A2WStage4p2ArmBuzzPolishTask` / `A2WStage4p2ArmBuzzPolishCfg` (`legged_gym/envs/a2w/stage4p2_arm_buzz_{task,config}.py`), `Stage4DualModeRunner`, moving-base Z1 `F_phys` (`C7` denoised) + ResMLP estimator.
- **Verified Evaluation Summary**:
  - Suite A `noforce` (Full DR + sensor noise, 3 seeds): `est_f` RMSE `0.811 N`, `est_v` `0.0303 m/s`, `NWC 0.007%`.
  - Suite A `force` (`[60, 30, 40] N`, Full DR + sensor noise, 3 seeds): `est_f` all `2.270 N`, nonzero `2.941 N` (`10.68%` rel), zero `0.940 N`.
  - Suite B (42 regimes, `0/42` fails): `No-DR` `in33 0.829 N` / `EE int 1.13 cm`; `PLAY-DR` `in33 0.985 N` / `out9 (80-100N) 2.092 N` / `EE int 1.64 cm`.
  - Closed-loop demos (`0` falls, `0.00%` NWC): `force60n 2-13s` parked 6 Hz buzz suppressed `78%-99%`, gripper held closed `0.0 rad`.
