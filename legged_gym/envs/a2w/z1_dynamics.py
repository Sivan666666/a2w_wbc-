"""Zero-privileged-leakage moving-base analytical kinematics, Jacobian, and inverse dynamics (RNEA)
for the Unitree Z1 6-DOF arm + movable gripper mounted on A2W (nominal a2wz1_stage2_force.urdf).

All computations are pure batched PyTorch (CPU/GPU), using ONLY nominal URDF parameters and
proprioceptive inputs (noisy q_arm, dq_arm, q_g, dq_g, tau_arm, IMU projected_gravity, base_ang_vel).
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

GRAVITY_MPS2 = 9.81
MOTOR_ARMATURE = 0.01  # Verified in stage2_force_task.py::_process_dof_props

# Exact nominal base_link -> link00 fixed mount offset from a2wz1_stage2_force.urdf
MOUNT_LINK00_XYZ = (0.174, 0.0, 0.142)

# Exact nominal revolute joint specifications: (name, xyz_from_parent, axis_char)
# Joints 0..5 are arm joint1..joint6; joint 6 is movable jointGripper (relative to link06).
Z1_REVOLUTE_JOINTS = (
    ('joint1',       (0.0,    0.0, 0.0585), 'z'),
    ('joint2',       (0.0,    0.0, 0.045),  'y'),
    ('joint3',       (-0.35,  0.0, 0.0),    'y'),
    ('joint4',       (0.218,  0.0, 0.057),  'y'),
    ('joint5',       (0.07,   0.0, 0.0),    'z'),
    ('joint6',       (0.0492, 0.0, 0.0),    'x'),
    ('jointGripper', (0.100,  0.0, 0.0),    'y'),  # link06 -> gripperStator(0.051) -> gripperMover(0.049)
)

# Exact end-effector force application point in link06 frame:
# link06 -> gripperStator (0.051, 0, 0) -> ee_gripper_link (0.135, 0, 0)
EE_OFFSET_IN_LINK06 = (0.186, 0.0, 0.0)

# Exact nominal URDF link inertials: (link_name, mass_kg, com_xyz, (ixx, ixy, ixz, iyy, iyz, izz))
Z1_MOVING_LINKS_BASE = (
    ('link01', 0.67332551, (0.00000247, -0.00025198, 0.02317169),
     (0.00128328, 0.00000006, 0.00000040, 0.00071931, -0.00000050, 0.00083936)),
    ('link02', 1.19132258, (-0.11012601, 0.00240029, 0.00158266),
     (0.00102138, -0.00062358, -0.00000513, 0.02429457, 0.00000210, 0.02466114)),
    ('link03', 0.83940874, (0.10609208, -0.00541815, 0.03476383),
     (0.00108061, 0.00008669, 0.00208102, 0.00954238, 0.00001332, 0.00886621)),
    ('link04', 0.56404563, (0.04366681, 0.00364738, -0.00170192),
     (0.00031576, -0.00008130, -0.00004091, 0.00092996, 0.00000596, 0.00097912)),
    ('link05', 0.38938492, (0.03121533, 0.0, 0.00646316),
     (0.00017605, -0.00000040, -0.00005689, 0.00055896, 0.00000013, 0.00053860)),
)

# Fixed children rigidly attached to link06 (combined into composite link06 via exact Steiner theorem):
# (link_name, offset_in_link06, rpy_in_link06, mass_kg, com_in_own_frame, (ixx, ixy, ixz, iyy, iyz, izz))
Z1_LINK06_FIXED_GROUP = (
    ('link06',           (0.0,   0.0, 0.0), (0.0, 0.0, 0.0), 0.28875807,
     (0.02415690, -0.00017355, -0.00143876),
     (0.00018328, -0.00000122, -0.00000054, 0.00014750, -0.00000008, 0.00014680)),
    ('wrist_up_mount',   (0.035, 0.0, 0.0), (-math.pi / 2.0, 0.0, 0.0), 0.001,
     (0.0, 0.0, 0.0), (0.000001, 0.0, 0.0, 0.000001, 0.0, 0.000001)),
    ('wrist_down_mount', (0.065, 0.0, 0.0), (-math.pi / 2.0, 0.0, 0.0), 0.001,
     (0.0, 0.0, 0.0), (0.000001, 0.0, 0.0, 0.000001, 0.0, 0.000001)),
    ('gripperStator',    (0.051, 0.0, 0.0), (0.0, 0.0, 0.0), 0.52603655,
     (0.04764427, -0.00035819, -0.00249162),
     (0.00038683, 0.00000359, -0.00007662, 0.00068614, -0.00000209, 0.00066293)),
    ('ee_gripper_link',  (0.186, 0.0, 0.0), (0.0, 0.0, 0.0), 0.001,
     (0.0, 0.0, 0.0), (0.001, 0.0, 0.0, 0.001, 0.0, 0.001)),
)

Z1_GRIPPER_MOVER = (
    'gripperMover', 0.27621302, (0.01320633, 0.00476708, 0.00380534),
    (0.00017716, -0.00001683, 0.00001786, 0.00026787, -0.00000262, 0.00035728),
)


def _sym_inertia_matrix(vals, dtype=torch.float64):
    ixx, ixy, ixz, iyy, iyz, izz = [float(v) for v in vals]
    return torch.tensor(
        [[ixx, ixy, ixz],
         [ixy, iyy, iyz],
         [ixz, iyz, izz]],
        dtype=dtype,
    )


def _rpy_to_rot_matrix(rpy, dtype=torch.float64):
    r, p, y = [float(v) for v in rpy]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=dtype)
    ry = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=dtype)
    rz = torch.tensor([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)
    return rz @ ry @ rx


def _combine_fixed_group(group, dtype=torch.float64):
    """Exact Steiner / parallel-axis combination of rigidly attached child links in parent frame."""
    total_m = 0.0
    m_com = torch.zeros(3, dtype=dtype)
    items = []
    for _name, p_off, rpy, m, com, iner6 in group:
        R = _rpy_to_rot_matrix(rpy, dtype=dtype)
        p_t = torch.tensor(p_off, dtype=dtype)
        c_t = torch.tensor(com, dtype=dtype)
        r_i = p_t + R @ c_t
        I_i = R @ _sym_inertia_matrix(iner6, dtype=dtype) @ R.T
        total_m += float(m)
        m_com = m_com + float(m) * r_i
        items.append((float(m), r_i, I_i))
    c_comb = m_com / total_m
    I_comb = torch.zeros((3, 3), dtype=dtype)
    eye3 = torch.eye(3, dtype=dtype)
    for m, r_i, I_i in items:
        d = r_i - c_comb
        I_comb = I_comb + I_i + m * (torch.dot(d, d) * eye3 - torch.outer(d, d))
    return total_m, c_comb, I_comb


def verify_against_urdf(urdf_path):
    """Pure-CPU verification that all nominal Z1 parameters match a2wz1_stage2_force.urdf (< 1e-8)."""
    tree = ET.parse(str(Path(urdf_path).resolve(strict=True)))
    root = tree.getroot()
    joints = {j.attrib['name']: j for j in root.findall('joint')}
    links = {l.attrib['name']: l for l in root.findall('link')}

    def _parse_vec(s):
        return [float(x) for x in s.strip().split()]

    # Verify mount offset
    bsj = joints['base_static_joint'].find('origin')
    mount_xyz = _parse_vec(bsj.attrib['xyz'])
    assert all(abs(a - b) < 1e-8 for a, b in zip(mount_xyz, MOUNT_LINK00_XYZ)), (mount_xyz, MOUNT_LINK00_XYZ)

    # Verify revolute joints 1..6
    axis_map = {'x': [1.0, 0.0, 0.0], 'y': [0.0, 1.0, 0.0], 'z': [0.0, 0.0, 1.0]}
    for jname, xyz, ax_c in Z1_REVOLUTE_JOINTS[:6]:
        j = joints[jname]
        j_xyz = _parse_vec(j.find('origin').attrib['xyz'])
        j_rpy = _parse_vec(j.find('origin').attrib.get('rpy', '0 0 0'))
        j_ax = _parse_vec(j.find('axis').attrib['xyz'])
        assert all(abs(a - b) < 1e-8 for a, b in zip(j_xyz, xyz)), (jname, j_xyz, xyz)
        assert all(abs(v) < 1e-8 for v in j_rpy), (jname, j_rpy)
        assert all(abs(a - b) < 1e-8 for a, b in zip(j_ax, axis_map[ax_c])), (jname, j_ax, ax_c)

    # Verify gripperStator + jointGripper + ee_gripper offsets
    gs_xyz = _parse_vec(joints['gripperStator'].find('origin').attrib['xyz'])
    ee_xyz = _parse_vec(joints['ee_gripper'].find('origin').attrib['xyz'])
    gm_xyz = _parse_vec(joints['jointGripper'].find('origin').attrib['xyz'])
    assert all(abs(a + b - c) < 1e-8 for a, b, c in zip(gs_xyz, ee_xyz, EE_OFFSET_IN_LINK06))
    assert all(abs(a + b - c) < 1e-8 for a, b, c in zip(gs_xyz, gm_xyz, Z1_REVOLUTE_JOINTS[6][1]))

    # Verify all link masses, COMs, and inertias
    all_specs = list(Z1_MOVING_LINKS_BASE) + [
        (name, m, com, iner6) for name, _off, _rpy, m, com, iner6 in Z1_LINK06_FIXED_GROUP
    ] + [Z1_GRIPPER_MOVER]
    for lname, m, com, iner6 in all_specs:
        iner = links[lname].find('inertial')
        um = float(iner.find('mass').attrib['value'])
        orig_el = iner.find('origin')
        ucom = _parse_vec(orig_el.attrib.get('xyz', '0 0 0')) if orig_el is not None else [0.0, 0.0, 0.0]
        ui = iner.find('inertia').attrib
        ui6 = [float(ui[k]) for k in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')]
        assert abs(um - m) < 1e-8, (lname, um, m)
        assert all(abs(a - b) < 1e-8 for a, b in zip(ucom, com)), (lname, ucom, com)
        assert all(abs(a - b) < 1e-8 for a, b in zip(ui6, iner6)), (lname, ui6, iner6)

    return {'urdf_verified': True, 'links_checked': len(all_specs), 'joints_checked': 7}


def _rot_axis_batch(axis_char, angle):
    """Batched 3x3 rotation matrix around cardinal axis ('x', 'y', 'z') for angle (N,)."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    z = torch.zeros_like(angle)
    o = torch.ones_like(angle)
    if axis_char == 'x':
        row0 = torch.stack((o, z, z), dim=-1)
        row1 = torch.stack((z, c, -s), dim=-1)
        row2 = torch.stack((z, s, c), dim=-1)
    elif axis_char == 'y':
        row0 = torch.stack((c, z, s), dim=-1)
        row1 = torch.stack((z, o, z), dim=-1)
        row2 = torch.stack((-s, z, c), dim=-1)
    elif axis_char == 'z':
        row0 = torch.stack((c, -s, z), dim=-1)
        row1 = torch.stack((s, c, z), dim=-1)
        row2 = torch.stack((z, z, o), dim=-1)
    else:
        raise ValueError('Unknown axis: ' + axis_char)
    return torch.stack((row0, row1, row2), dim=-2)  # (N, 3, 3)


def rot_yaw_from_base(projected_gravity):
    """Reconstruct exact R_yaw_from_base = R_y(pitch) @ R_x(roll) purely from IMU projected_gravity (N, 3).

    Convention matches Isaac Gym ZYX Euler:
      projected_gravity = R_b^T [0, 0, -1] = [sin(pitch), -cos(pitch)*sin(roll), -cos(pitch)*cos(roll)].
      For any vector v_base expressed in base_link frame, v_yaw = R_yaw_from_base @ v_base
      is expressed in the horizontal base_yaw frame (z vertical up, x forward along base yaw).
    """
    g_norm = torch.norm(projected_gravity, dim=-1, keepdim=True).clamp(min=1e-6)
    g = projected_gravity / g_norm
    gx, gy, gz = g[:, 0], g[:, 1], g[:, 2]
    # roll = atan2(-gy, -gz), pitch = atan2(gx, sqrt(gy^2 + gz^2))
    roll = torch.atan2(-gy, -gz)
    pitch = torch.atan2(gx, torch.sqrt(gy * gy + gz * gz).clamp(min=1e-8))
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    z = torch.zeros_like(roll)
    # R_y(pitch) @ R_x(roll)
    row0 = torch.stack((cp, sp * sr, sp * cr), dim=-1)
    row1 = torch.stack((z, cr, -sr), dim=-1)
    row2 = torch.stack((-sp, cp * sr, cp * cr), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)  # (N, 3, 3)


class Z1MovingBaseDynamics:
    """Batched GPU/CPU moving-base analytical Z1 kinematics, EE Jacobian, and RNEA inverse dynamics."""

    def __init__(self, device='cpu', dtype=torch.float32, armature=MOTOR_ARMATURE):
        self.device = torch.device(device)
        self.dtype = dtype
        self.armature = float(armature)

        self.mount_xyz = torch.tensor(MOUNT_LINK00_XYZ, dtype=dtype, device=self.device)
        self.ee_offset_link6 = torch.tensor(EE_OFFSET_IN_LINK06, dtype=dtype, device=self.device)
        self.joint_axes = tuple(ax for _, _, ax in Z1_REVOLUTE_JOINTS)
        self.joint_offsets = [
            torch.tensor(xyz, dtype=dtype, device=self.device) for _, xyz, _ in Z1_REVOLUTE_JOINTS
        ]
        axis_vecs = {'x': (1.0, 0.0, 0.0), 'y': (0.0, 1.0, 0.0), 'z': (0.0, 0.0, 1.0)}
        self.joint_unit_axes = [
            torch.tensor(axis_vecs[ax], dtype=dtype, device=self.device) for ax in self.joint_axes
        ]

        # Build 7 moving bodies: link01..link05, composite link06 (+gripperStator+mounts+ee), gripperMover
        masses = []
        coms = []
        inertias = []
        for _name, m, com, iner6 in Z1_MOVING_LINKS_BASE:
            masses.append(float(m))
            coms.append(torch.tensor(com, dtype=dtype, device=self.device))
            inertias.append(_sym_inertia_matrix(iner6, dtype=dtype).to(self.device))

        m6, c6, I6 = _combine_fixed_group(Z1_LINK06_FIXED_GROUP, dtype=torch.float64)
        masses.append(float(m6))
        coms.append(c6.to(device=self.device, dtype=dtype))
        inertias.append(I6.to(device=self.device, dtype=dtype))

        _, mg, cg, Ig6 = Z1_GRIPPER_MOVER
        masses.append(float(mg))
        coms.append(torch.tensor(cg, dtype=dtype, device=self.device))
        inertias.append(_sym_inertia_matrix(Ig6, dtype=dtype).to(self.device))

        self.masses = masses            # list of 7 floats
        self.coms = coms                # list of 7 (3,) tensors
        self.inertias = inertias        # list of 7 (3, 3) tensors
        self.eye3 = torch.eye(3, dtype=dtype, device=self.device)

    def forward_kinematics_and_jacobian(self, q_arm, q_g=None):
        """Compute batched FK in base_link frame and 3x6 EE linear Jacobian J_v_b.

        Args:
            q_arm: (N, 6) joint1..joint6 angles [rad]
            q_g: (N, 1) or (N,) jointGripper angle [rad] (defaults to 0.0)
        Returns:
            ee_pos_b: (N, 3) ee_gripper_link position in base_link frame
            J_v_b: (N, 3, 6) linear velocity Jacobian of ee_gripper_link w.r.t. q_arm in base_link frame
            frames: dict with R_list (7), p_list (7), z_list (7), dp_list (7)
        """
        N = q_arm.shape[0]
        if q_g is None:
            qg = torch.zeros((N,), dtype=q_arm.dtype, device=q_arm.device)
        else:
            qg = q_g.reshape(N)
        q_all = [q_arm[:, i] for i in range(6)] + [qg]

        R_prev = self.eye3.unsqueeze(0).expand(N, 3, 3)
        p_prev = self.mount_xyz.unsqueeze(0).expand(N, 3)

        R_list, p_list, z_list, dp_list = [], [], [], []
        for k in range(7):
            dp_k = torch.matmul(R_prev, self.joint_offsets[k])  # (N, 3)
            p_k = p_prev + dp_k
            z_k = torch.matmul(R_prev, self.joint_unit_axes[k])  # (N, 3)
            R_local = _rot_axis_batch(self.joint_axes[k], q_all[k])
            R_k = torch.bmm(R_prev, R_local)

            R_list.append(R_k)
            p_list.append(p_k)
            z_list.append(z_k)
            dp_list.append(dp_k)

            R_prev = R_k
            p_prev = p_k

        ee_pos_b = p_list[5] + torch.matmul(R_list[5], self.ee_offset_link6)  # (N, 3)
        J_cols = []
        for k in range(6):
            r_ee = ee_pos_b - p_list[k]
            J_cols.append(torch.cross(z_list[k], r_ee, dim=-1))
        J_v_b = torch.stack(J_cols, dim=-1)  # (N, 3, 6)

        frames = {'R': R_list, 'p': p_list, 'z': z_list, 'dp': dp_list}
        return ee_pos_b, J_v_b, frames

    def moving_base_rnea(
        self,
        q_arm,
        dq_arm=None,
        ddq_arm=None,
        q_g=None,
        dq_g=None,
        ddq_g=None,
        projected_gravity=None,
        base_ang_vel=None,
        base_ang_acc=None,
        use_coriolis=True,
        use_inertia=True,
        frames=None,
    ):
        """Batched Moving-Base Recursive Newton-Euler Algorithm (RNEA) for arm joint1..joint6 torques.

        Uses ONLY nominal URDF masses/COMs/inertias and proprioceptive inputs (projected_gravity,
        base_ang_vel, q, dq, causal finite-diff ddq/base_ang_acc).
        """
        N = q_arm.shape[0]
        dev, dt = q_arm.device, q_arm.dtype

        if frames is None:
            _, _, frames = self.forward_kinematics_and_jacobian(q_arm, q_g)
        R_list, z_list, dp_list = frames['R'], frames['z'], frames['dp']

        zeros3 = torch.zeros((N, 3), dtype=dt, device=dev)
        zeros1 = torch.zeros((N,), dtype=dt, device=dev)

        if projected_gravity is None:
            g_unit = torch.tensor((0.0, 0.0, -1.0), dtype=dt, device=dev).unsqueeze(0).expand(N, 3)
        else:
            g_unit = projected_gravity / torch.norm(projected_gravity, dim=-1, keepdim=True).clamp(min=1e-6)
        # Apparent base linear acceleration in RNEA: a_0 = -g_base
        a_base = -GRAVITY_MPS2 * g_unit  # (N, 3)

        w_prev = base_ang_vel if (use_coriolis and base_ang_vel is not None) else zeros3
        al_prev = base_ang_acc if (use_inertia and base_ang_acc is not None) else zeros3
        # Shift base acceleration from base_link origin to link00 mount origin
        r_m = self.mount_xyz.unsqueeze(0).expand(N, 3)
        a_prev = a_base
        if use_inertia and base_ang_acc is not None:
            a_prev = a_prev + torch.cross(al_prev, r_m, dim=-1)
        if use_coriolis and base_ang_vel is not None:
            a_prev = a_prev + torch.cross(w_prev, torch.cross(w_prev, r_m, dim=-1), dim=-1)

        dq_list = (
            [dq_arm[:, i] for i in range(6)] + [dq_g.reshape(N) if dq_g is not None else zeros1]
            if (use_coriolis and dq_arm is not None)
            else [zeros1] * 7
        )
        ddq_list = (
            [ddq_arm[:, i] for i in range(6)] + [ddq_g.reshape(N) if ddq_g is not None else zeros1]
            if (use_inertia and ddq_arm is not None)
            else [zeros1] * 7
        )

        # Forward recursion (k = 0..6 for links 1..6 + gripperMover)
        F_list, N_list, rc_list = [], [], []
        for k in range(7):
            z_k = z_list[k]
            dp_k = dp_list[k]
            R_k = R_list[k]
            dq_k = dq_list[k].unsqueeze(-1)    # (N, 1)
            ddq_k = ddq_list[k].unsqueeze(-1)  # (N, 1)

            w_k = w_prev + z_k * dq_k
            al_k = al_prev + z_k * ddq_k + torch.cross(w_prev, z_k * dq_k, dim=-1)
            a_k = (
                a_prev
                + torch.cross(al_prev, dp_k, dim=-1)
                + torch.cross(w_prev, torch.cross(w_prev, dp_k, dim=-1), dim=-1)
            )

            rc_k = torch.matmul(R_k, self.coms[k])  # (N, 3)
            ac_k = (
                a_k
                + torch.cross(al_k, rc_k, dim=-1)
                + torch.cross(w_k, torch.cross(w_k, rc_k, dim=-1), dim=-1)
            )
            F_k = self.masses[k] * ac_k

            # I_k^b = R_k @ I_k @ R_k^T
            I_k_b = torch.bmm(torch.matmul(R_k, self.inertias[k]), R_k.transpose(-1, -2))
            Iw_k = torch.bmm(I_k_b, w_k.unsqueeze(-1)).squeeze(-1)
            Ial_k = torch.bmm(I_k_b, al_k.unsqueeze(-1)).squeeze(-1)
            N_k = Ial_k + torch.cross(w_k, Iw_k, dim=-1)

            F_list.append(F_k)
            N_list.append(N_k)
            rc_list.append(rc_k)

            w_prev = w_k
            al_prev = al_k
            a_prev = a_k

        # Backward recursion (k = 6..0)
        f_next = zeros3
        n_next = zeros3
        taus = [None] * 6
        for k in range(6, -1, -1):
            f_k = F_list[k] + f_next
            n_k = N_list[k] + torch.cross(rc_list[k], F_list[k], dim=-1) + n_next
            if k < 6:
                n_k = n_k + torch.cross(dp_list[k + 1], f_next, dim=-1)
                tau_k = (z_list[k] * n_k).sum(dim=-1)
                if use_inertia and ddq_arm is not None and self.armature > 0.0:
                    tau_k = tau_k + self.armature * ddq_arm[:, k]
                taus[k] = tau_k
            f_next = f_k
            n_next = n_k

        return torch.stack(taus, dim=-1)  # (N, 6)

    def compute_f_phys(
        self,
        q_arm,
        tau_arm,
        projected_gravity,
        dq_arm=None,
        ddq_arm=None,
        q_g=None,
        dq_g=None,
        ddq_g=None,
        base_ang_vel=None,
        base_ang_acc=None,
        damping_lambda=0.02,
        f_clip_n=150.0,
        use_coriolis=True,
        use_inertia=True,
    ):
        """Compute moving-base analytical EE external force estimate F_phys_yaw (N, 3) in horizontal base_yaw frame.

        Sign convention (verified against PhysX):
          tau_motor + J_v^T F_ext = tau_model
          => J_v^T F_ext = tau_model - tau_motor = -delta_tau, where delta_tau = tau_motor - tau_model
          => F_phys_base = (J_v J_v^T + lambda^2 I_3)^(-1) J_v (tau_model - tau_motor)
          => F_phys_yaw  = R_yaw_from_base(projected_gravity) @ F_phys_base.
        """
        ee_pos_b, J_v_b, frames = self.forward_kinematics_and_jacobian(q_arm, q_g)
        tau_model = self.moving_base_rnea(
            q_arm=q_arm,
            dq_arm=dq_arm,
            ddq_arm=ddq_arm,
            q_g=q_g,
            dq_g=dq_g,
            ddq_g=ddq_g,
            projected_gravity=projected_gravity,
            base_ang_vel=base_ang_vel,
            base_ang_acc=base_ang_acc,
            use_coriolis=use_coriolis,
            use_inertia=use_inertia,
            frames=frames,
        )
        delta_tau = tau_arm - tau_model  # (N, 6)
        tau_ext = -delta_tau             # J_v^T F_ext

        # Batched damped least squares: (J J^T + lambda^2 I) F_base = J tau_ext
        JJt = torch.bmm(J_v_b, J_v_b.transpose(-1, -2))  # (N, 3, 3)
        reg = (float(damping_lambda) ** 2) * self.eye3.unsqueeze(0)
        rhs = torch.bmm(J_v_b, tau_ext.unsqueeze(-1))    # (N, 3, 1)
        f_base = torch.linalg.solve(JJt + reg, rhs).squeeze(-1)  # (N, 3)

        R_yaw = rot_yaw_from_base(projected_gravity)     # (N, 3, 3)
        f_yaw = torch.bmm(R_yaw, f_base.unsqueeze(-1)).squeeze(-1)  # (N, 3)
        if f_clip_n is not None and float(f_clip_n) > 0.0:
            f_yaw = f_yaw.clamp(-float(f_clip_n), float(f_clip_n))
            f_base = f_base.clamp(-float(f_clip_n), float(f_clip_n))

        return {
            'f_phys_yaw': f_yaw,
            'f_phys_base': f_base,
            'tau_model': tau_model,
            'delta_tau': delta_tau,
            'J_v_b': J_v_b,
            'ee_pos_b': ee_pos_b,
        }
