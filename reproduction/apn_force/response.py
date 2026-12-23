"""Five-horizon response supervision. Future truth is label-only, never an input."""
import torch

PROFILE = 'force_query_response_5x12_mse_v1'
SPEC = {
    'horizons': [1, 2, 3, 4, 5], 'dt': .02, 'output': [5, 12],
    'reference': 'each future frame relative to the SAME current frame t',
    'velocity_frame': 'fixed full base frame at t',
    'position_rotation_frame': 'fixed base-yaw frame at t',
    'rotation_representation': 'shortest relative rotation vector',
    'loss': 'MSE; squared shortest quaternion distance for rotations',
    'velocity_xy_std': .5, 'velocity_z_std': 1.,
    'position_stds': [.1 ** .5, .1, .05, .5],
    'position_kernel_weights': [9., 2., 3., 4.5],
    'position_kernel_reduction': 'weighted mean of squared normalized residuals',
    'angular_std_rad': 1., 'group_weights': [1., 1., 1., 1.],
    'auxiliary_coefficient': 1., 'reduction': 'mean over valid horizons and four groups',
    'invalid': 'mask terminal/timeout crossings and unavailable rollout-tail futures',
    'rollout_extra_steps': 0, 'future_truth_actor_input': False,
}


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def multiply(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True),
                      aw * bv + bw * av + torch.cross(av, bv, dim=-1)), -1)


def rotate(q, v):
    t = 2 * torch.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q[..., 1:], t, dim=-1)


def yaw_quat(q):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = torch.zeros_like(yaw)
    return torch.stack((torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)), -1)


def rotvec_to_quat(v):
    # sinc is smooth at zero; unlike division by ||v||, its gradient stays finite.
    angle = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return torch.cat((torch.cos(angle / 2), .5 * torch.sinc(angle / (2 * torch.pi)) * v), -1)


def quat_to_rotvec(q):
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    q = torch.where(q[..., :1] < 0, -q, q)
    length = torch.linalg.vector_norm(q[..., 1:], dim=-1, keepdim=True)
    angle = 2 * torch.atan2(length, q[..., :1].clamp_min(0))
    scale = torch.where(length > 1e-7, angle / length.clamp_min(1e-7), 2 * torch.ones_like(length))
    return scale * q[..., 1:]


def rotation_error_sq(pred, truth):
    error = multiply(rotvec_to_quat(pred), conjugate(rotvec_to_quat(truth)))
    return quat_to_rotvec(error).square().sum(-1)


@torch.no_grad()
def build_targets(states, done):
    """states [T+1,N,14]: v_world3, base_q4, EE_world_p3, EE_world_q4.

    done[i] means transition i -> i+1 auto-reset. No trajectory crosses it.
    Only 24 original PPO transitions are collected; tail horizons are masked.
    """
    steps, n = done.shape
    assert states.shape == (steps + 1, n, 14)
    targets = states.new_zeros(steps, n, 5, 12)
    valid = torch.zeros(steps, n, 5, device=states.device, dtype=torch.bool)
    for k in range(1, 6):
        count = steps + 1 - k
        if count <= 0:
            continue
        start, end = states[:count], states[k:k + count]
        qb = start[..., 3:7]
        qy = yaw_quat(qb)
        dv = rotate(conjugate(qb), end[..., :3] - start[..., :3])
        dp = rotate(conjugate(qy), end[..., 7:10] - start[..., 7:10])
        rb = multiply(end[..., 3:7], conjugate(qb))
        re = multiply(end[..., 10:14], conjugate(start[..., 10:14]))
        rb = multiply(multiply(conjugate(qy), rb), qy)
        re = multiply(multiply(conjugate(qy), re), qy)
        target = torch.cat((dv, quat_to_rotvec(rb), dp, quat_to_rotvec(re)), -1)
        live = torch.ones(count, n, device=done.device, dtype=torch.bool)
        for j in range(k):
            live &= ~done[j:j + count]
        finite = torch.isfinite(start).all(-1) & torch.isfinite(end).all(-1)
        if not finite[live].all():
            raise FloatingPointError('Nonfinite live response truth')
        valid[:count, :, k - 1] = live
        targets[:count, :, k - 1] = torch.where(live[..., None], target, torch.zeros_like(target))
    return targets, valid


def response_loss(pred, target, valid):
    """Positive loss only: no reward sign, exp/tanh transform, or dt factor."""
    if pred.shape != target.shape or pred.shape[-2:] != (5, 12) or valid.shape != pred.shape[:-1]:
        raise ValueError('Response target ABI mismatch')
    # Also shield invalid entries from NaNs before nonlinear computations.
    pred = torch.where(valid[..., None], pred, torch.zeros_like(pred))
    target = torch.where(valid[..., None], target, torch.zeros_like(target))
    dv = pred[..., :3] - target[..., :3]
    dp = pred[..., 6:9] - target[..., 6:9]
    lv = (dv[..., :2].square().sum(-1) / .25 + dv[..., 2].square()) / 3
    lp = dp.square().mean(-1) * sum(w / s ** 2 for w, s in zip(SPEC['position_kernel_weights'], SPEC['position_stds'])) / sum(SPEC['position_kernel_weights'])
    lb = rotation_error_sq(pred[..., 3:6], target[..., 3:6]) / 3
    le = rotation_error_sq(pred[..., 9:12], target[..., 9:12]) / 3
    losses = torch.stack((lv, lb, lp, le), -1)
    denom = valid.sum().clamp_min(1)
    groups = (losses * valid[..., None]).sum((0, 1)) / denom
    return groups.mean(), dict(zip(('response_velocity_mse', 'response_base_rotation_mse',
                                    'response_ee_position_mse', 'response_ee_rotation_mse'), groups.unbind()))
