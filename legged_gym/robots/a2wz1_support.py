"""Ground-relative height and wheel support from the original terrain and robot assets."""

import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial import ConvexHull


def _rpy_matrix(rpy):
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def collision_vertices(urdf, body_name):
    collision = ET.parse(urdf).getroot().find(f"link[@name='{body_name}']/collision")
    origin = collision.find('origin')
    translation = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
    rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
    mesh = collision.find('geometry/mesh')
    if mesh is not None:
        path = (urdf.parent / mesh.get('filename')).resolve()
        assert origin is None or origin.get('rpy', '0 0 0') == '0 0 0', body_name
        raw = path.read_bytes()
        count = int.from_bytes(raw[80:84], 'little')
        if len(raw) == 84 + 50 * count:
            dtype = np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
            vertices = np.frombuffer(raw, dtype, count, 84)['v'].reshape(-1, 3)
        else:
            vertices = np.array([line.split()[1:4] for line in raw.decode().splitlines()
                                 if line.strip().startswith('vertex ')], dtype=float)
        vertices = np.unique(vertices, axis=0).astype(np.float64)
        vertices = vertices[ConvexHull(vertices).vertices]
        scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
        return vertices * scale + translation, path

    cyl = collision.find('geometry/cylinder')
    if cyl is not None:
        radius = float(cyl.get('radius'))
        half_len = 0.5 * float(cyl.get('length'))
        angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False, dtype=np.float64)
        cx = radius * np.cos(angles)
        cy = radius * np.sin(angles)
        top = np.stack((cx, cy, np.full_like(cx, half_len)), axis=-1)
        bot = np.stack((cx, cy, np.full_like(cx, -half_len)), axis=-1)
        local = np.concatenate((top, bot), axis=0)
        rot = _rpy_matrix(rpy)
        return (local @ rot.T) + translation, urdf

    raise ValueError(f'Unsupported collision geometry on {body_name}')


def wheel_vertex_table(urdf, body_names, device):
    assert len(body_names) == 4
    wheels = [collision_vertices(urdf, name)[0] for name in body_names]
    width = max(len(vertices) for vertices in wheels)
    # Repeating a hull vertex preserves the minimum over each wheel.
    padded = [np.pad(vertices, ((0, width - len(vertices)), (0, 0)), mode='edge')
              for vertices in wheels]
    return torch.tensor(np.stack(padded), dtype=torch.float32, device=device)


def ground_cell(heightfield, xy, terrain):
    grid = (xy + terrain.border_size) / terrain.horizontal_scale
    x, y = grid.unbind(-1)
    x = x.clamp(0, heightfield.shape[0] - 1)
    y = y.clamp(0, heightfield.shape[1] - 1)
    i = x.floor().long().clamp(max=heightfield.shape[0] - 2)
    j = y.floor().long().clamp(max=heightfield.shape[1] - 2)
    samples = torch.stack((heightfield[i, j], heightfield[i + 1, j],
                           heightfield[i, j + 1], heightfield[i + 1, j + 1]), dim=-1)
    return samples.to(xy.dtype) * terrain.vertical_scale, x - i, y - j


def base_ground_height(heightfield, xy, terrain):
    if heightfield is None:
        return torch.zeros(xy.shape[:-1], dtype=xy.dtype, device=xy.device)
    samples, x, y = ground_cell(heightfield, xy, terrain)
    a, b, c, d = samples.unbind(-1)
    return torch.lerp(torch.lerp(a, b, x), torch.lerp(c, d, x), y)


def wheel_gap_lower(heightfield, wheel_state, vertices, terrain):
    """Lowest URDF collision vertex minus highest sample in the cell below it (or z=0 plane)."""
    position, quat = wheel_state[..., :3], wheel_state[..., 3:7]
    x, y, z, w = quat.unbind(-1)
    world_z = torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w),
                           1 - 2 * (x.square() + y.square())), dim=-1)
    index = torch.bmm(world_z.transpose(0, 1), vertices.transpose(1, 2)).argmin(-1)
    wheel_id = torch.arange(vertices.shape[0], device=vertices.device)[:, None]
    local = vertices[wheel_id, index].transpose(0, 1)
    vector = quat[..., :3]
    twice_cross = 2 * torch.cross(vector, local, dim=-1)
    offset = local + quat[..., 3:4] * twice_cross + torch.cross(vector, twice_cross, dim=-1)
    bottom = position + offset
    if heightfield is None:
        return bottom[..., 2]
    samples, _, _ = ground_cell(heightfield, bottom[..., :2], terrain)
    return bottom[..., 2] - samples.amax(-1)


def height_score(height, cfg):
    error = height - cfg.base_height_target
    outside = (cfg.base_height_comfort_min - height).clamp_min(0) + (
        height - cfg.base_height_comfort_max).clamp_min(0)
    return 1 - 0.10 * (error / cfg.base_height_near_scale).square() - (
        outside / cfg.base_height_outer_scale).square()


def air_steps(previous, gap, episode_steps, threshold):
    continuing = torch.where(episode_steps[:, None] > 1, previous, 0)
    return torch.where(gap > threshold, continuing + 1, 0)


def sustained_air_cost(steps, dt, cfg):
    seconds = steps * dt
    return ((seconds - cfg.wheel_air_grace_s) / cfg.wheel_air_ramp_s).clamp(0, 1).mean(dim=1)
