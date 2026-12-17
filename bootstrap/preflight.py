#!/usr/bin/env python3
"""CPU and static acceptance checks. Never imports Isaac Gym or legged_gym.envs."""
import ast
import contextlib
import hashlib
import importlib.metadata as metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configs():
    # Parent package initializers import Gym; load only pure config definitions.
    import numpy as np
    base = load_file('unifp_base_config_cpu', CODE / 'legged_gym/envs/base/base_config.py')
    ns = {'BaseConfig': base.BaseConfig, 'np': np}
    for path in ['legged_gym/envs/base/legged_robot_config.py', 'legged_gym/envs/b2/b2z1_pos_force_config.py']:
        tree = ast.parse((CODE / path).read_text(), filename=path)
        tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
        exec(compile(tree, path, 'exec'), ns)
    return ns['B2Z1PosForceRoughCfg'](), ns['B2Z1PosForceRoughCfgPPO']()


def robot_check(cfg):
    path = Path(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=str(CODE)))
    assert path.is_absolute() and path.is_file(), str(path)
    robot = ET.parse(str(path)).getroot()
    links = {e.attrib['name'] for e in robot.findall('link')}
    joints = robot.findall('joint')
    children = [e.find('child').attrib['link'] for e in joints]
    assert len(children) == len(set(children)), 'Multiple parents'
    roots = links - set(children)
    assert roots == {'base_link'}, sorted(roots)
    edges = {}
    for joint in joints:
        parent = joint.find('parent').attrib['link']
        child = joint.find('child').attrib['link']
        assert parent in links and child in links
        edges.setdefault(parent, []).append(child)
    visited = set()
    def walk(name):
        assert name not in visited, 'Cycle: ' + name
        visited.add(name)
        for child in edges.get(name, []):
            walk(child)
    walk('base_link')
    assert visited == links, 'Disconnected links'
    meshes = sorted({e.attrib['filename'] for e in robot.findall('.//mesh')})
    missing = [n for n in meshes if not (path.parent / n).is_file()]
    assert not missing, missing
    movable = [e.attrib['name'] for e in joints if e.attrib['type'] != 'fixed']
    assert len(movable) == cfg.env.num_actions + cfg.env.num_gripper_joints
    assert set(movable) == set(cfg.init_state.default_joint_angles)
    # Verify declared joint names; actual Isaac Gym DOF ordering is a GPU-stage check.
    mount = robot.find("joint[@name='base_static_joint']")
    assert mount.attrib['type'] == 'fixed'
    return {'urdf': str(path), 'sha256': sha(path), 'links': len(links),
            'roots': sorted(roots), 'connected': True, 'mesh_files': len(meshes),
            'missing_meshes': missing, 'movable_joints': movable,
            'policy_actions': cfg.env.num_actions,
            'expected_policy_joints_in_urdf_order': movable[:-cfg.env.num_gripper_joints],
            'held_joints_in_urdf_order': movable[-cfg.env.num_gripper_joints:],
            'mount_parent': mount.find('parent').attrib['link'],
            'mount_child': mount.find('child').attrib['link'],
            'mount_origin': mount.find('origin').attrib,
            'runtime_dof_order_verified': False}


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU preflight requires hidden CUDA'
    assert sys.version_info[:2] == (3, 8), sys.version
    assert Path(sys.prefix).resolve() == (ROOT / 'envs/unifp').resolve()
    import numpy as np
    import torch
    assert np.__version__ == '1.23.5'
    assert torch.__version__ == '2.3.1+sm120'
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    cfg, train_cfg = configs()
    robot = robot_check(cfg)
    helpers = load_file('unifp_geometry_cpu', CODE / 'legged_gym/utils/isaacgym_utils.py')
    source_tree = ast.parse((CODE / 'legged_gym/envs/b2/legged_robot_b2z1_pos_force.py').read_text())
    assert not any(isinstance(n, ast.Name) and n.id == 'get_euler_xyz' for n in ast.walk(source_tree)), 'Unsupported Gym Euler helper still referenced'
    function = next(n for n in source_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_euler_xyz_tensor')
    namespace = {'torch': torch, 'np': np, 'euler_from_quat': helpers.euler_from_quat}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'euler_batch_check', 'exec'), namespace)
    s = 2 ** -0.5
    quaternions = torch.tensor([[0., 0., 0., 1.], [0., 0., s, s], [-s, 0., 0., s], [0., s, 0., s]])
    angles = namespace['get_euler_xyz_tensor'](quaternions)
    expected = torch.tensor([[0., 0., 0.], [0., 0., np.pi / 2], [-np.pi / 2, 0., 0.], [0., np.pi / 2, 0.]])
    assert torch.allclose(angles, expected, atol=5e-4), angles
    assert namespace['get_euler_xyz_tensor'](quaternions.repeat(32, 1)).shape == (128, 3)
    origins = {}
    for name in ['legged_gym', 'isaacgym', 'torch', 'numpy', 'params_proto', 'pydelatin', 'wandb', 'tensorboard', 'scipy', 'yaml', 'matplotlib']:
        spec = importlib.util.find_spec(name)
        assert spec is not None, name
        origins[name] = spec.origin
        assert str(ROOT) + '/' in str(Path(spec.origin).resolve()), (name, spec.origin)
    assert origins['legged_gym'] == str(CODE / 'legged_gym/__init__.py')
    assert str(ROOT / 'third_party/isaacgym') in origins['isaacgym']
    policy = load_file('unifp_actor_critic_cpu', CODE / 'legged_gym/b2_gym_learn/ppo_cse_pf/actor_critic.py')
    torch.manual_seed(1)
    with contextlib.redirect_stdout(io.StringIO()):
        model = policy.ActorCritic(cfg.env.num_observations, cfg.env.num_privileged_obs,
                                   cfg.env.num_pred_obs, cfg.env.num_single_obs, cfg.env.num_actions,
                                   actor_hidden_dims=train_cfg.policy.actor_hidden_dims,
                                   critic_hidden_dims=train_cfg.policy.critic_hidden_dims).cpu().eval()
    obs = torch.randn(2, cfg.env.num_observations)
    priv = torch.randn(2, cfg.env.num_privileged_obs)
    with torch.no_grad():
        info = {}
        actions = model.act_inference({'obs': obs}, info)
        values = model.evaluate(priv)
        latent = model.get_student_latent(obs)
        sampled = model.act(obs)
    assert list(actions.shape) == [2, cfg.env.num_actions]
    assert list(values.shape) == [2, 1]
    assert list(latent.shape) == [2, cfg.env.num_pred_obs]
    assert sampled.shape == actions.shape
    assert all(torch.isfinite(t).all().item() for t in [actions, values, latent, sampled])
    checkpoint = ROOT / 'tmp/cpu-policy-state.pt'
    torch.save(model.state_dict(), str(checkpoint))
    model.load_state_dict(torch.load(str(checkpoint), map_location='cpu', weights_only=True))
    with torch.no_grad():
        assert torch.equal(actions, model.act_inference({'obs': obs}, {}))
    checkpoint_hash = sha(checkpoint)
    checkpoint.unlink()
    symlinks = []
    for folder in [ROOT / 'envs/unifp', ROOT / 'support/blackwell', ROOT / 'third_party/isaacgym']:
        for path in folder.rglob('*'):
            if path.is_symlink() and '/data/zyf/video2door' in str(path.resolve()):
                symlinks.append(str(path))
    assert not symlinks, symlinks
    for path in (ROOT / 'envs/unifp/lib/python3.8/site-packages').glob('*.pth'):
        assert '/data/zyf/video2door' not in path.read_text(), str(path)
    library_checks = {}
    for path in [ROOT / 'third_party/isaacgym/python/isaacgym/_bindings/linux-x86_64/gym_38.so',
                 ROOT / 'support/blackwell/libvulkan_video2door_device_select.so',
                 ROOT / 'envs/unifp/lib/python3.8/site-packages/torch/lib/libtorch_cuda.so']:
        assert path.is_file(), str(path)
        result = subprocess.run(['ldd', str(path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert result.returncode == 0 and 'not found' not in result.stdout, result.stdout
        assert '/data/zyf/video2door' not in result.stdout, result.stdout
        library_checks[str(path)] = result.stdout.strip().splitlines()
    assert not any(n == 'isaacgym' or n.startswith('isaacgym.') for n in sys.modules)
    assert 'legged_gym.envs' not in sys.modules
    assert not torch.cuda.is_initialized()
    report = {'status': 'CPU/static checks passed; GPU runtime not verified',
              'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
              'package_origins': origins, 'robot': robot,
              'policy': {'observations': cfg.env.num_observations, 'single_observation': cfg.env.num_single_obs,
                         'privileged_observations': cfg.env.num_privileged_obs, 'prediction': cfg.env.num_pred_obs,
                         'actions_shape': list(actions.shape), 'value_shape': list(values.shape),
                         'latent_shape': list(latent.shape), 'state_roundtrip_sha256': checkpoint_hash,
                         'cpu_only': True, 'optimizer_updates': 0},
              'libraries': library_checks, 'cuda_initialized': False, 'gym_imported': False,
              'old_project_runtime_symlinks': symlinks,
              'euler_batch_conversion': 'identity and 90-degree axes; 4- and 128-element batches passed',
              'force_curriculum_start_iteration': cfg.commands.force_start_step,
              'force_curriculum_note': 'Environment gates force application at global_steps > force_start_step * 24; short runs do not establish force control.',
              'gpu_checks_deferred': ['Gym import/extension build', 'CUDA kernel execution',
                                      'PhysX simulation', 'Vulkan rendering', 'runtime DOF order',
                                      'training/checkpoint resume', 'force curriculum']}
    (ROOT / 'reports/preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    distributions = {d.metadata['Name']: d.version for d in metadata.distributions() if d.metadata['Name']}
    (ROOT / 'reports/environment.json').write_text(json.dumps({'versions': distributions, 'origins': origins}, indent=2) + '\n')
    (ROOT / 'reports/dependency-lock.txt').write_text('\n'.join('%s==%s' % item for item in sorted(distributions.items())) + '\n')
    print(json.dumps({'status': report['status'], 'policy': report['policy'], 'robot_connected': True,
                      'missing_meshes': [], 'gpu_tests_run': False}, indent=2))


if __name__ == '__main__':
    main()
