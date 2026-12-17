"""Stage 2.1 Force-Polish Task inside Isaac Gym 1.0rc3.

Surgical fixes on top of A2WStage2ForceTask (leaving Stage 1 & Stage 2 historical classes untouched):
1. Remove 45.57-deg (-g_z > 0.7) reward-hack cutoff from arm_deviation and thigh_calf_deviation,
   and add tilt_comfort = -8.0 * max(0, tilt_rad - 0.61)^2 (strictly 0 for tilt <= 35 deg).
2. Align ee_pos_hybrid, ee_raw_world, and _compute_admittance_target horizontal rotation to
   orthogonal horizontal base_yaw_quat (anchored at link0_pos_w, world z), guaranteeing
   ||ee_pos_hybrid - ee_target_hybrid||_2 == ||ee_pos_world - ee_target_world||_2 at any pitch.
3. Replace uniform 3D cube force sampling with stratified magnitude (35% [3,15] N, 65% [15,40] N)
   x direction mixture (30% pure single-axis +-X/+-Y/+-Z, 70% isotropic 3D), clamped to +-30 N / <=40 N.
"""
import torch
from isaacgym.torch_utils import quat_apply, quat_rotate_inverse, torch_rand_float

from legged_gym.envs.a2w.hipa_sym_task import A2WHipASymTask
from legged_gym.envs.a2w.stage2_force_task import A2WStage2ForceTask


def sample_stratified_3d_force(
    n,
    max_axis,
    max_norm,
    device,
    scale=1.0,
    small_band_prob=0.35,
    small_range=(3.0, 15.0),
    high_range=(15.0, 40.0),
    single_axis_prob=0.30,
):
    """Stratified magnitude + single-axis/3D-isotropic mixture bounded by +-max_axis and <=max_norm."""
    s = float(scale)
    if n == 0 or s <= 1e-6:
        return torch.zeros((n, 3), dtype=torch.float32, device=device)

    # 1. Magnitude strata: 35% [3, 15] N, 65% [15, 40] N (scaled by curriculum s)
    u_mag = torch.rand(n, device=device)
    mag_small = torch_rand_float(small_range[0] * s, small_range[1] * s, (n, 1), device=device).squeeze(1)
    mag_high = torch_rand_float(high_range[0] * s, high_range[1] * s, (n, 1), device=device).squeeze(1)
    mag = torch.where(u_mag < float(small_band_prob), mag_small, mag_high)

    # 2. Direction mixture: 30% pure single axis (+-X, +-Y, +-Z equal prob), 70% isotropic 3D unit vector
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

    # 3. Scale and enforce strict per-axis +-max_axis and 3D norm <= max_norm
    f = direction * mag.unsqueeze(1)
    f = f.clamp(-float(max_axis), float(max_axis))
    norm = torch.norm(f, dim=1, keepdim=True).clamp(min=1e-6)
    f = f * (float(max_norm) / norm).clamp(max=1.0)
    return f


def compute_orthogonal_yaw_ee_and_admittance(
    link0_pos_w,
    yaw_q,
    ee_pos_w,
    ee_goal_hybrid,
    f_ext_w,
    f_cmd_local,
    admittance_kp,
    ws_x_range,
    ws_y_range,
    ws_z_range,
    ws_shoulder_z_offset,
    ws_shoulder_max_radius,
):
    """Pure tensor helper for orthogonal horizontal base_yaw EE & admittance targets (testable on CPU)."""
    n = link0_pos_w.shape[0]
    device = link0_pos_w.device
    dtype = link0_pos_w.dtype

    # Raw world target: horizontal xy rotated by pure yaw_q around link0_pos_w, world z
    pos_b = torch.zeros((n, 3), dtype=dtype, device=device)
    pos_b[:, 0] = ee_goal_hybrid[:, 0]
    pos_b[:, 1] = ee_goal_hybrid[:, 1]
    ee_raw_world = link0_pos_w + quat_apply(yaw_q, pos_b)
    ee_raw_world[:, 2] = ee_goal_hybrid[:, 2]

    # Actual EE position expressed in the same orthogonal horizontal base_yaw frame + world z
    ee_yaw = quat_rotate_inverse(yaw_q, ee_pos_w - link0_pos_w)
    ee_pos_hybrid = torch.stack((ee_yaw[:, 0], ee_yaw[:, 1], ee_pos_w[:, 2]), dim=1)

    # Admittance shift in horizontal base_yaw frame + world z
    f_net_w = f_ext_w + quat_apply(yaw_q, f_cmd_local)
    has_force = torch.norm(f_net_w, dim=1) > 1e-6
    if not bool(has_force.any()):
        return (
            ee_raw_world,
            ee_pos_hybrid,
            ee_goal_hybrid.clone(),
            ee_raw_world.clone(),
            torch.zeros((n, 3), dtype=dtype, device=device),
        )

    delta_w = f_net_w / float(admittance_kp)
    delta_yaw = quat_rotate_inverse(yaw_q, delta_w)
    tx = ee_goal_hybrid[:, 0] + delta_yaw[:, 0]
    ty = ee_goal_hybrid[:, 1] + delta_yaw[:, 1]
    tz = ee_goal_hybrid[:, 2] + delta_w[:, 2]

    # Workspace clamp (unchanged box + shoulder reach upper radius)
    x_lo, x_hi = ws_x_range
    y_lo, y_hi = ws_y_range
    z_lo, z_hi = ws_z_range
    tx = tx.clamp(float(x_lo), float(x_hi))
    ty = ty.clamp(float(y_lo), float(y_hi))
    tz = tz.clamp(float(z_lo), float(z_hi))

    z_sh = link0_pos_w[:, 2] + float(ws_shoulder_z_offset)
    dz_sh = tz - z_sh
    r_sh = torch.sqrt(tx * tx + ty * ty + dz_sh * dz_sh).clamp(min=1e-6)
    r_scale = (float(ws_shoulder_max_radius) / r_sh).clamp(max=1.0)
    tx = tx * r_scale
    ty = ty * r_scale
    tz = (z_sh + dz_sh * r_scale).clamp(float(z_lo), float(z_hi))

    shifted_h = torch.stack((tx, ty, tz), dim=1)
    ee_target_hybrid = torch.where(has_force.unsqueeze(1), shifted_h, ee_goal_hybrid)
    admittance_delta_hybrid = ee_target_hybrid - ee_goal_hybrid

    tgt_b = torch.zeros((n, 3), dtype=dtype, device=device)
    tgt_b[:, 0] = ee_target_hybrid[:, 0]
    tgt_b[:, 1] = ee_target_hybrid[:, 1]
    ee_target_world = link0_pos_w + quat_apply(yaw_q, tgt_b)
    ee_target_world[:, 2] = ee_target_hybrid[:, 2]
    return ee_raw_world, ee_pos_hybrid, ee_target_hybrid, ee_target_world, admittance_delta_hybrid


class A2WStage2p1ForceTask(A2WStage2ForceTask):
    def _init_buffers(self):
        super()._init_buffers()
        # Full force range from update 0 (isomorphic warm-start from Stage 2 M10K)
        self.force_curriculum_scale = 1.0

    def set_force_curriculum_for_update(self, update_idx):
        w_end = int(self.cfg.commands.force_warmup_end_update)
        r_end = int(self.cfg.commands.force_ramp_end_update)
        if w_end == 0 and r_end == 0:
            self.force_curriculum_scale = 1.0
            return self.force_curriculum_scale
        return super().set_force_curriculum_for_update(update_idx)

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

        max_axis = float(self.cfg.commands.force_per_axis_max_n) * s
        max_norm = float(self.cfg.commands.force_norm_max_n) * s
        small_p = float(self.cfg.commands.force_small_band_prob)
        small_r = tuple(self.cfg.commands.force_small_band_range_n)
        high_r = tuple(self.cfg.commands.force_high_band_range_n)
        single_p = float(self.cfg.commands.force_single_axis_prob)

        # Sample local candidates (so pure single-axis forces align cleanly with robot base_yaw X/Y/Z!)
        f_ext_local_cand = sample_stratified_3d_force(
            n, max_axis, max_norm, self.device,
            scale=s, small_band_prob=small_p, small_range=small_r, high_range=high_r, single_axis_prob=single_p,
        )
        f_ext_cand = quat_apply(self.base_yaw_quat[env_ids], f_ext_local_cand)
        f_cmd_cand = sample_stratified_3d_force(
            n, max_axis, max_norm, self.device,
            scale=s, small_band_prob=small_p, small_range=small_r, high_range=high_r, single_axis_prob=single_p,
        )

        # Preserves exact Stage 2 regime proportions: 25% zero, 25% passive, 25% active, 12.5% combined, 12.5% equilibrium
        mode_u = torch.rand(n, device=self.device)
        f_ext = torch.zeros((n, 3), device=self.device)
        f_cmd = torch.zeros((n, 3), device=self.device)

        m_pass = (mode_u >= 0.25) & (mode_u < 0.50)
        m_act = (mode_u >= 0.50) & (mode_u < 0.75)
        m_comb = (mode_u >= 0.75) & (mode_u < 0.875)
        m_bal = (mode_u >= 0.875)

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

    def update_curr_ee_goal(self, allow_resample=True, resample_mask=None):
        # Preserve parent resampling, analytical Z1 FK on reset frames, ee_goal_orn_quat, and Critic ee_rel_link0_pose
        A2WHipASymTask.update_curr_ee_goal(self, allow_resample=allow_resample, resample_mask=resample_mask)
        link0_pos_w, _ = self._get_link0_pose()
        yaw_q = self.base_yaw_quat
        (
            self.ee_raw_world,
            self.ee_pos_hybrid,
            self.ee_target_hybrid,
            self.ee_target_world,
            self.admittance_delta_hybrid,
        ) = compute_orthogonal_yaw_ee_and_admittance(
            link0_pos_w=link0_pos_w,
            yaw_q=yaw_q,
            ee_pos_w=self.ee_pos,
            ee_goal_hybrid=self.ee_goal_hybrid,
            f_ext_w=self.current_f_ext_world,
            f_cmd_local=self.current_f_cmd_local,
            admittance_kp=self.admittance_kp,
            ws_x_range=self.cfg.commands.ws_x_range,
            ws_y_range=self.cfg.commands.ws_y_range,
            ws_z_range=self.cfg.commands.ws_z_range,
            ws_shoulder_z_offset=self.cfg.commands.ws_shoulder_z_offset,
            ws_shoulder_max_radius=self.cfg.commands.ws_shoulder_max_radius,
        )
        self.curr_ee_goal_cart_world = self.ee_raw_world

    # ---- Fix 1a: Remove 45.57-deg (-g_z > 0.7) reward-hack cutoff ----
    def _reward_arm_deviation(self):
        return (self.dof_pos[:, self.ari] - self.default_dof_pos[:, self.ari]).abs().sum(dim=1)

    def _reward_thigh_calf_deviation(self):
        idx = self.li[[1, 2, 4, 5, 7, 8, 10, 11]]
        return (self.dof_pos[:, idx] - self.default_dof_pos[:, idx]).abs().sum(dim=1)

    # ---- Fix 1b: High-angle soft fence (strictly 0 for tilt <= 35 deg = 0.61 rad) ----
    def _reward_tilt_comfort(self):
        tilt_rad = torch.acos((-self.projected_gravity[:, 2]).clamp(-1.0, 1.0))
        excess = (tilt_rad - float(self.cfg.rewards.tilt_comfort_limit_rad)).clamp(min=0.0)
        return excess.square()
