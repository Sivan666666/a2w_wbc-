"""Stage 2 Clean 60N Task inside Isaac Gym 1.0rc3 (clean minimalist branch directly from main / Stage 2.2).

Preserves 100% of A2WStage2p2ForceTask's natural posture reward structure (ZERO extra reward walls).
Adds only:
1. Physically aligned anisotropic [60, 30, 40] N (||F||_2 <= 60 N) force curriculum (u=200..2200),
   3-band stratified sampling (35% [3,15], 35% [15,35], 30% [35,60] N), reachable single-axis selection
   (<=30N all 6 axes, (30,40] +-X/+-Z, >40 +-X), and combined-mode net admittance bounding.
2. Purely read-only diagnostic telemetry in check_termination() (front thighs, rear wheel x_yaw, rear calves,
   arm acceleration & action rate) without touching any reward function.
"""
import torch
from isaacgym.torch_utils import quat_apply, quat_rotate_inverse, torch_rand_float

from legged_gym.envs.a2w.stage2p2_force_task import (
    A2WStage2p2ForceTask,
    compute_conditioned_orientation_weight,
)

__all__ = [
    'A2WStage2Clean60nTask',
    'clean60n_curriculum_limits',
    'clamp_anisotropic_force',
    'bound_combined_forces_anisotropic',
    'sample_clean60n_aniso_3d_force',
    'compute_annealed_entropy_coef',
    'compute_rear_wheel_x_yaw',
    'compute_conditioned_orientation_weight',
]


def compute_annealed_entropy_coef(
    update_idx,
    start_coef=0.0020,
    end_coef=0.0004,
    start_update=200,
    end_update=6000,
):
    """Linearly anneal PPO entropy_coef from start_coef (u <= start_update) to end_coef (u >= end_update)."""
    u = int(update_idx)
    if u <= int(start_update):
        return float(start_coef)
    if u >= int(end_update):
        return float(end_coef)
    alpha = float(u - int(start_update)) / float(max(int(end_update) - int(start_update), 1))
    return float(start_coef) + alpha * (float(end_coef) - float(start_coef))


def clean60n_curriculum_limits(
    update_idx,
    warmup_end=200,
    ramp_end=2200,
    start_axis_xyz=(30.0, 30.0, 30.0),
    start_norm=40.0,
    end_axis_xyz=(60.0, 30.0, 40.0),
    end_norm=60.0,
):
    """Linearly expand anisotropic force ceiling from ([30,30,30], 40N) at u<=200 to ([60,30,40], 60N) at u>=2200."""
    u = int(update_idx)
    if u <= int(warmup_end):
        alpha = 0.0
    elif u >= int(ramp_end):
        alpha = 1.0
    else:
        alpha = float(u - int(warmup_end)) / float(max(int(ramp_end) - int(warmup_end), 1))
    axis_lim_xyz = tuple(
        float(start_axis_xyz[i]) + alpha * (float(end_axis_xyz[i]) - float(start_axis_xyz[i]))
        for i in range(3)
    )
    norm_lim = float(start_norm) + alpha * (float(end_norm) - float(start_norm))
    scale_vs_end = norm_lim / max(float(end_norm), 1e-6)
    return axis_lim_xyz, norm_lim, scale_vs_end


def clamp_anisotropic_force(f, axis_lim_xyz, norm_lim):
    """Clamp force tensor (N, 3) to per-axis box [-lx, lx] x [-ly, ly] x [-lz, lz] and L2 norm <= norm_lim."""
    lim_t = torch.tensor(
        [float(axis_lim_xyz[0]), float(axis_lim_xyz[1]), float(axis_lim_xyz[2])],
        dtype=f.dtype,
        device=f.device,
    ).unsqueeze(0)
    f = torch.maximum(torch.minimum(f, lim_t), -lim_t)
    norm = torch.norm(f, dim=1, keepdim=True).clamp(min=1e-6)
    f = f * (float(norm_lim) / norm).clamp(max=1.0)
    return f


def bound_combined_forces_anisotropic(f_ext_local, f_cmd_local, axis_lim_xyz, norm_lim):
    """Jointly scale (f_ext_local, f_cmd_local) by k in (0, 1] so f_ext_local + f_cmd_local obeys [lx,ly,lz] & norm_lim."""
    if f_ext_local.shape[0] == 0:
        return f_ext_local, f_cmd_local
    f_net = f_ext_local + f_cmd_local
    lim_t = torch.tensor(
        [float(axis_lim_xyz[0]), float(axis_lim_xyz[1]), float(axis_lim_xyz[2])],
        dtype=f_net.dtype,
        device=f_net.device,
    ).unsqueeze(0)
    axis_scale = (lim_t / f_net.abs().clamp(min=1e-6)).amin(dim=1, keepdim=True)
    norm_scale = float(norm_lim) / torch.norm(f_net, dim=1, keepdim=True).clamp(min=1e-6)
    k = torch.minimum(axis_scale, norm_scale).clamp(max=1.0)
    return f_ext_local * k, f_cmd_local * k


def sample_clean60n_aniso_3d_force(
    n,
    axis_lim_xyz,
    norm_lim,
    device,
    end_norm=60.0,
    band_probs=(0.35, 0.35, 0.30),
    band_ranges=((3.0, 15.0), (15.0, 35.0), (35.0, 60.0)),
    single_axis_prob=0.30,
):
    """3-band stratified magnitude + 30% reachable single-axis / 70% 3D mixture within [lx,ly,lz] & norm_lim."""
    lx, ly, lz = float(axis_lim_xyz[0]), float(axis_lim_xyz[1]), float(axis_lim_xyz[2])
    if n == 0 or float(norm_lim) <= 1e-6 or max(lx, ly, lz) <= 1e-6:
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
    is_high_band = (u_mag >= p1)
    mag = torch.where(u_mag < p0, m0, torch.where(u_mag < p1, m1, m2))

    # 3D direction: isotropic for small/mid bands; ellipsoid-aligned for high band when anisotropic
    raw_g = torch.randn((n, 3), dtype=torch.float32, device=device)
    iso = raw_g / torch.norm(raw_g, dim=1, keepdim=True).clamp(min=1e-6)
    aniso_active = (lx > max(ly, lz) + 1e-6)
    if aniso_active:
        lim_vec = torch.tensor([lx, ly, lz], dtype=torch.float32, device=device).unsqueeze(0)
        aniso_dir = raw_g * lim_vec
        aniso_dir = aniso_dir / torch.norm(aniso_dir, dim=1, keepdim=True).clamp(min=1e-6)
        dir_3d = torch.where(is_high_band.unsqueeze(1), aniso_dir, iso)
    else:
        dir_3d = iso

    # Reachable pure single-axis direction:
    # - mag <= min(ly, lz) (= 30 N): all 6 axes (+-X, +-Y, +-Z)
    # - min(ly, lz) < mag <= max(ly, lz) (= (30, 40] N): 4 axes (+-X, +-Z)
    # - mag > max(ly, lz) (> 40 N): 2 axes (+-X only)
    axis_dirs_6 = torch.tensor(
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
    pure = axis_dirs_6[torch.randint(0, 6, (n,), device=device)]
    if aniso_active:
        if lz >= ly:
            axis_dirs_4 = axis_dirs_6[[0, 1, 4, 5]]  # +-X, +-Z
        else:
            axis_dirs_4 = axis_dirs_6[[0, 1, 2, 3]]  # +-X, +-Y
        pure_4 = axis_dirs_4[torch.randint(0, 4, (n,), device=device)]
        pure_x = axis_dirs_6[torch.randint(0, 2, (n,), device=device)]  # +-X
        m_mid_reach = (mag > min(ly, lz)) & (mag <= max(ly, lz))
        m_hi_x = mag > max(ly, lz)
        pure = torch.where(m_mid_reach.unsqueeze(1), pure_4, pure)
        pure = torch.where(m_hi_x.unsqueeze(1), pure_x, pure)

    is_single = (torch.rand(n, device=device) < float(single_axis_prob)).unsqueeze(1)
    direction = torch.where(is_single, pure, dir_3d)

    f = direction * mag.unsqueeze(1)
    return clamp_anisotropic_force(f, axis_lim_xyz, norm_lim)


def compute_rear_wheel_x_yaw(base_yaw_quat, root_pos_w, rear_wheel_pos_w):
    """Read-only diagnostic helper: RR/RL wheel longitudinal x in horizontal base_yaw frame."""
    rr_yaw = quat_rotate_inverse(base_yaw_quat, rear_wheel_pos_w[:, 0, :] - root_pos_w)
    rl_yaw = quat_rotate_inverse(base_yaw_quat, rear_wheel_pos_w[:, 1, :] - root_pos_w)
    return torch.stack((rr_yaw[:, 0], rl_yaw[:, 0]), dim=1)


class A2WStage2Clean60nTask(A2WStage2p2ForceTask):
    def _init_buffers(self):
        super()._init_buffers()
        self.force_axis_limit_xyz_n = tuple(float(v) for v in self.cfg.commands.force_start_per_axis_max_xyz_n)
        self.force_axis_limit_n = max(self.force_axis_limit_xyz_n)
        self.force_norm_limit_n = float(self.cfg.commands.force_start_norm_max_n)
        self.force_curriculum_scale = self.force_norm_limit_n / max(float(self.cfg.commands.force_norm_max_n), 1e-6)

    def set_force_curriculum_for_update(self, update_idx):
        axis_lim_xyz, norm_lim, scale_vs_end = clean60n_curriculum_limits(
            update_idx=update_idx,
            warmup_end=int(self.cfg.commands.force_warmup_end_update),
            ramp_end=int(self.cfg.commands.force_ramp_end_update),
            start_axis_xyz=tuple(self.cfg.commands.force_start_per_axis_max_xyz_n),
            start_norm=float(self.cfg.commands.force_start_norm_max_n),
            end_axis_xyz=tuple(self.cfg.commands.force_per_axis_max_xyz_n),
            end_norm=float(self.cfg.commands.force_norm_max_n),
        )
        self.force_axis_limit_xyz_n = axis_lim_xyz
        self.force_axis_limit_n = max(axis_lim_xyz)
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
            axis_lim_xyz = tuple(float(v) for v in self.cfg.commands.force_per_axis_max_xyz_n)
            norm_lim = float(self.cfg.commands.force_norm_max_n)
        else:
            axis_lim_xyz = tuple(float(v) for v in self.force_axis_limit_xyz_n)
            norm_lim = float(self.force_norm_limit_n)

        band_probs = tuple(self.cfg.commands.force_band_probs)
        band_ranges = tuple(tuple(r) for r in self.cfg.commands.force_band_ranges_n)
        single_p = float(self.cfg.commands.force_single_axis_prob)
        end_norm = float(self.cfg.commands.force_norm_max_n)

        f_ext_local_cand = sample_clean60n_aniso_3d_force(
            n, axis_lim_xyz, norm_lim, self.device,
            end_norm=end_norm, band_probs=band_probs, band_ranges=band_ranges, single_axis_prob=single_p,
        )
        f_cmd_cand = sample_clean60n_aniso_3d_force(
            n, axis_lim_xyz, norm_lim, self.device,
            end_norm=end_norm, band_probs=band_probs, band_ranges=band_ranges, single_axis_prob=single_p,
        )

        # Regime mixture: 25% zero, 22.5% passive, 20% active, 12.5% combined (net-bounded), 20% equilibrium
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

        if bool(m_pass.any()):
            f_ext[m_pass] = quat_apply(self.base_yaw_quat[env_ids[m_pass]], f_ext_local_cand[m_pass])
        f_cmd[m_act] = f_cmd_cand[m_act]
        if bool(m_comb.any()):
            fe_c, fc_c = bound_combined_forces_anisotropic(
                f_ext_local_cand[m_comb], f_cmd_cand[m_comb], axis_lim_xyz, norm_lim
            )
            f_ext[m_comb] = quat_apply(self.base_yaw_quat[env_ids[m_comb]], fe_c)
            f_cmd[m_comb] = fc_c
        if bool(m_bal.any()):
            bal_ids = env_ids[m_bal]
            f_cmd_b = f_cmd_cand[m_bal]
            f_cmd[m_bal] = f_cmd_b
            f_ext[m_bal] = -quat_apply(self.base_yaw_quat[bal_ids], f_cmd_b)

        self.target_f_ext_world[env_ids] = f_ext
        self.target_f_cmd_local[env_ids] = f_cmd

    def check_termination(self):
        super().check_termination()
        # Pure read-only telemetry (NOT used in any reward term)
        dof_acc_arm_sq = self._reward_dof_acc_arm().detach().clone()
        self.capture['dof_acc_arm_sq'] = dof_acc_arm_sq
        self.capture['dof_acc_arm_rms'] = torch.sqrt((dof_acc_arm_sq / 6.0).clamp(min=0.0))
        self.capture['action_rate_sq'] = self._reward_action_rate().detach().clone()
        self.capture['action_rate_arm_sq'] = (
            (self.raw_actions[:, 12:18] - self.last_actions[:, 12:18]).square().sum(dim=1).detach().clone()
        )
        self.capture['front_thigh_fr_fl'] = torch.stack(
            (self.dof_pos[:, self.li[1]], self.dof_pos[:, self.li[4]]), dim=1
        ).detach().clone()
        rear_pos_w = self.rigid_state[:, self.wheel_body_fr_fl_rr_rl_indices[2:4], :3]
        self.capture['rear_wheel_x_yaw'] = compute_rear_wheel_x_yaw(
            self.base_yaw_quat, self.root_states[:, :3], rear_pos_w
        ).detach().clone()
        self.capture['rear_calf_rr_rl'] = torch.stack(
            (self.dof_pos[:, self.li[8]], self.dof_pos[:, self.li[11]]), dim=1
        ).detach().clone()
