"""Stage 2.2 Force & Conditioned-Posture Task inside Isaac Gym 1.0rc3.

Upgrades on top of A2WStage2p1ForceTask (leaving Stage 1, Stage 2, Stage 2.1 classes untouched):
1. Task-conditioned orientation reward:
   w_ori(z_tgt, F) = -(0.5 + 2.5 * smoothstep(z_tgt, 0.40, 0.65) * exp(-(max(||F_ext||, ||F_cmd||) / 15.0)^2))
   -> level stance (-3.0) when EE is high & unloaded; natural forward-leaning (-0.5) when EE is low OR heavy force
      is demanded (including heavy wall-pushing equilibrium where F_ext + R_yaw F_cmd = 0).
2. Smooth 40 N -> 100 N 3D EE force curriculum (u=0..199 hold 40N, u=200..3200 linear to 100N, u=3200..10000 full 100N)
   with 3-band magnitude strata (25% [3,15], 35% [15,45], 40% [45,100] N), 30% pure single-axis, 20% equilibrium,
   and 0.40 s trapezoidal force ramp.
"""
import torch
from isaacgym.torch_utils import quat_apply, torch_rand_float

from legged_gym.envs.a2w.stage2p1_force_task import A2WStage2p1ForceTask


def compute_conditioned_orientation_weight(
    z_tgt,
    f_ext_w,
    f_cmd_local,
    base_w=0.5,
    extra_w=2.5,
    z_lo=0.40,
    z_hi=0.65,
    f_sigma=15.0,
):
    """Pure tensor helper for smooth task-conditioned orientation weight (CPU-testable).

    Returns:
        effective_neg_weight: Tensor (N,) in [-(base_w + extra_w), -base_w]
        multiplier: Tensor (N,) = effective_neg_weight / (-base_w) in [1.0, 1.0 + extra_w/base_w]
    """
    t = ((z_tgt - float(z_lo)) / max(float(z_hi) - float(z_lo), 1e-6)).clamp(0.0, 1.0)
    g_z = t * t * (3.0 - 2.0 * t)
    f_ext_norm = torch.norm(f_ext_w, dim=1)
    f_cmd_norm = torch.norm(f_cmd_local, dim=1)
    f_demand = torch.maximum(f_ext_norm, f_cmd_norm)
    g_f = torch.exp(-torch.square(f_demand / float(f_sigma)))
    effective_neg_weight = -(float(base_w) + float(extra_w) * g_z * g_f)
    multiplier = 1.0 + (float(extra_w) / max(float(base_w), 1e-6)) * g_z * g_f
    return effective_neg_weight, multiplier


def stage2p2_curriculum_limits(
    update_idx,
    warmup_end=200,
    ramp_end=3200,
    start_axis=30.0,
    start_norm=40.0,
    end_axis=100.0,
    end_norm=100.0,
):
    """Linearly expand force ceiling from (30N axis / 40N norm) at u<=200 to (100N / 100N) at u>=3200."""
    u = int(update_idx)
    if u <= int(warmup_end):
        alpha = 0.0
    elif u >= int(ramp_end):
        alpha = 1.0
    else:
        alpha = float(u - int(warmup_end)) / float(max(int(ramp_end) - int(warmup_end), 1))
    axis_lim = float(start_axis) + alpha * (float(end_axis) - float(start_axis))
    norm_lim = float(start_norm) + alpha * (float(end_norm) - float(start_norm))
    scale_vs_end = norm_lim / max(float(end_norm), 1e-6)
    return axis_lim, norm_lim, scale_vs_end


def sample_stage2p2_3d_force(
    n,
    axis_lim,
    norm_lim,
    device,
    end_norm=100.0,
    band_probs=(0.25, 0.35, 0.40),
    band_ranges=((3.0, 15.0), (15.0, 45.0), (45.0, 100.0)),
    single_axis_prob=0.30,
):
    """3-band stratified magnitude + 30% pure single-axis / 70% isotropic 3D mixture, bounded by axis_lim & norm_lim."""
    if n == 0 or float(norm_lim) <= 1e-6 or float(axis_lim) <= 1e-6:
        return torch.zeros((n, 3), dtype=torch.float32, device=device)

    s = float(norm_lim) / max(float(end_norm), 1e-6)
    p0 = float(band_probs[0])
    p1 = p0 + float(band_probs[1])
    r0, r1, r2 = band_ranges

    dev_str = str(device)
    u_mag = torch.rand(n, device=device)
    m0 = torch_rand_float(r0[0] * s, r0[1] * s, (n, 1), device=dev_str).squeeze(1)
    m1 = torch_rand_float(r1[0] * s, r1[1] * s, (n, 1), device=dev_str).squeeze(1)
    m2 = torch_rand_float(r2[0] * s, r2[1] * s, (n, 1), device=dev_str).squeeze(1)
    mag = torch.where(u_mag < p0, m0, torch.where(u_mag < p1, m1, m2))

    iso = torch.randn((n, 3), dtype=torch.float32, device=device)
    iso = iso / torch.norm(iso, dim=1, keepdim=True).clamp(min=1e-6)

    axis_dirs = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    ax_idx = torch.randint(0, 6, (n,), device=device)
    pure = axis_dirs[ax_idx]

    is_single = (torch.rand(n, device=device) < float(single_axis_prob)).unsqueeze(1)
    direction = torch.where(is_single, pure, iso)

    f = direction * mag.unsqueeze(1)
    f = f.clamp(-float(axis_lim), float(axis_lim))
    norm = torch.norm(f, dim=1, keepdim=True).clamp(min=1e-6)
    f = f * (float(norm_lim) / norm).clamp(max=1.0)
    return f


class A2WStage2p2ForceTask(A2WStage2p1ForceTask):
    def _init_buffers(self):
        super()._init_buffers()
        self.force_axis_limit_n = float(self.cfg.commands.force_start_per_axis_max_n)
        self.force_norm_limit_n = float(self.cfg.commands.force_start_norm_max_n)
        self.force_curriculum_scale = self.force_norm_limit_n / max(float(self.cfg.commands.force_norm_max_n), 1e-6)

    def set_force_curriculum_for_update(self, update_idx):
        axis_lim, norm_lim, scale_vs_end = stage2p2_curriculum_limits(
            update_idx=update_idx,
            warmup_end=int(self.cfg.commands.force_warmup_end_update),
            ramp_end=int(self.cfg.commands.force_ramp_end_update),
            start_axis=float(self.cfg.commands.force_start_per_axis_max_n),
            start_norm=float(self.cfg.commands.force_start_norm_max_n),
            end_axis=float(self.cfg.commands.force_per_axis_max_n),
            end_norm=float(self.cfg.commands.force_norm_max_n),
        )
        self.force_axis_limit_n = axis_lim
        self.force_norm_limit_n = norm_lim
        self.force_curriculum_scale = scale_vs_end
        return self.force_curriculum_scale

    def _resample_force_targets(self, env_ids):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        s = float(self.force_curriculum_scale)
        t_lo, t_hi = self.cfg.commands.force_duration_range_s
        self.force_duration[env_ids] = torch_rand_float(t_lo / self.dt, t_hi / self.dt, (n, 1), device=self.device).squeeze(1)
        self.force_timer[env_ids] = 0.0

        if s <= 1e-6 or self.cfg.env.teleop_mode:
            self.target_f_ext_world[env_ids] = 0.0
            self.target_f_cmd_local[env_ids] = 0.0
            return

        if s >= 0.9999:
            axis_lim = float(self.cfg.commands.force_per_axis_max_n)
            norm_lim = float(self.cfg.commands.force_norm_max_n)
        else:
            axis_lim = float(self.force_axis_limit_n)
            norm_lim = float(self.force_norm_limit_n)

        band_probs = tuple(self.cfg.commands.force_band_probs)
        band_ranges = tuple(tuple(r) for r in self.cfg.commands.force_band_ranges_n)
        single_p = float(self.cfg.commands.force_single_axis_prob)
        end_norm = float(self.cfg.commands.force_norm_max_n)

        f_ext_local_cand = sample_stage2p2_3d_force(
            n, axis_lim, norm_lim, self.device,
            end_norm=end_norm, band_probs=band_probs, band_ranges=band_ranges, single_axis_prob=single_p,
        )
        f_ext_cand = quat_apply(self.base_yaw_quat[env_ids], f_ext_local_cand)
        f_cmd_cand = sample_stage2p2_3d_force(
            n, axis_lim, norm_lim, self.device,
            end_norm=end_norm, band_probs=band_probs, band_ranges=band_ranges, single_axis_prob=single_p,
        )

        # Regime mixture: 25% zero, 22.5% passive, 20.0% active, 12.5% combined, 20.0% equilibrium
        p_z = float(self.cfg.commands.force_zero_prob)
        p_pass_end = p_z + float(self.cfg.commands.force_regime_passive_prob)
        p_act_end = p_pass_end + float(self.cfg.commands.force_regime_active_prob)
        p_comb_end = p_act_end + float(self.cfg.commands.force_regime_combined_prob)

        mode_u = torch.rand(n, device=self.device)
        f_ext = torch.zeros((n, 3), device=self.device)
        f_cmd = torch.zeros((n, 3), device=self.device)

        m_pass = (mode_u >= p_z) & (mode_u < p_pass_end)
        m_act = (mode_u >= p_pass_end) & (mode_u < p_act_end)
        m_comb = (mode_u >= p_act_end) & (mode_u < p_comb_end)
        m_bal = (mode_u >= p_comb_end)

        f_ext[m_pass] = f_ext_cand[m_pass]
        f_cmd[m_act] = f_cmd_cand[m_act]
        f_ext[m_comb] = f_ext_cand[m_comb]
        f_cmd[m_comb] = f_cmd_cand[m_comb]
        if bool(m_bal.any()):
            bal_ids = env_ids[m_bal]
            f_cmd_b = f_cmd_cand[m_bal]
            f_cmd[m_bal] = f_cmd_b
            f_ext[m_bal] = -quat_apply(self.base_yaw_quat[bal_ids], f_cmd_b)

        self.target_f_ext_world[env_ids] = f_ext
        self.target_f_cmd_local[env_ids] = f_cmd

    # ---- Upgrade 1: Task-conditioned orientation reward ----
    def _reward_orientation(self):
        _, mult = compute_conditioned_orientation_weight(
            z_tgt=self.ee_target_hybrid[:, 2],
            f_ext_w=self.current_f_ext_world,
            f_cmd_local=self.current_f_cmd_local,
            base_w=abs(float(self.cfg.rewards.scales.orientation)),
            extra_w=float(self.cfg.rewards.cond_ori_extra_scale),
            z_lo=float(self.cfg.rewards.cond_ori_z_low),
            z_hi=float(self.cfg.rewards.cond_ori_z_high),
            f_sigma=float(self.cfg.rewards.cond_ori_force_sigma_n),
        )
        return mult * torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
