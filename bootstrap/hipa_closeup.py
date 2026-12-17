#!/usr/bin/env python3
"""Render 2 wrist/gripper closeup PNGs (jointGripper=0.0 rad and -0.785 rad) to verify DAE +90deg X visual fix."""
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def main():
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi, gymutil
    import matplotlib
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    from legged_gym.envs.a2w.hipa_task import A2WHipATask
    from legged_gym.envs.a2w.hipa_task_config import A2WHipACfg
    from legged_gym.utils import class_to_dict

    run = Path(os.environ['UNIFP_RUN'])
    torch.set_num_threads(2)
    cfg = A2WHipACfg()
    cfg.env.num_envs = 1
    cfg.env.teleop_mode = True
    cfg.noise.add_noise = False
    cfg.domain_rand.randomize_pd_gains = False
    cfg.domain_rand.randomize_action_delay = False
    cfg.init_state.origin_perturb_range = 0.0
    cfg.init_state.rand_yaw_range = 0.0

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    env = A2WHipATask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    try:
        # Check link00 rigid body pose vs base_link + [0.174, 0, 0.142]
        env.gym.refresh_actor_root_state_tensor(env.sim)
        env.gym.refresh_rigid_body_state_tensor(env.sim)
        link0_pos, link0_quat = env._get_link0_pose()
        from isaacgym.torch_utils import quat_apply
        expected_link0 = env.root_states[:, :3] + quat_apply(env.root_states[:, 3:7], env.link0_offset.unsqueeze(0))
        link0_err = float((link0_pos - expected_link0).abs().max().item())
        assert link0_err < 1e-4, f'link00 offset mismatch: {link0_err}'

        cam_props = gymapi.CameraProperties()
        cam_props.width = 1280
        cam_props.height = 720
        cam = env.gym.create_camera_sensor(env.envs[0], cam_props)
        assert cam >= 0
        font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 22)

        outputs = {}
        # Pose arm forward horizontally (joint2=1.2, joint3=-1.2, rest 0) so wrist/gripper are clearly visible
        for label, g_angle in [('gripper_closed_0p0rad.png', 0.0), ('gripper_open_m0p785rad.png', -0.785)]:
            env.dof_pos[:] = env.default_dof_pos
            env.dof_pos[0, env.ari[1]] = 1.2
            env.dof_pos[0, env.ari[2]] = -1.2
            env.dof_pos[0, env.gi] = g_angle
            env.dof_vel[:] = 0.0
            env.set_gripper_target(g_angle)
            idx = torch.tensor([0], dtype=torch.int32, device=env.device)
            env.gym.set_dof_state_tensor_indexed(
                env.sim, isaacgym.gymtorch.unwrap_tensor(env.dof_state), isaacgym.gymtorch.unwrap_tensor(idx), 1
            )
            env.gym.simulate(env.sim)
            env.gym.fetch_results(env.sim, True)
            env.gym.refresh_rigid_body_state_tensor(env.sim)
            ee_p = env.rigid_state[0, env.gripper_idx, 0:3].cpu().numpy()
            # Side-oblique closeup of wrist + gripper
            env.gym.set_camera_location(
                cam, env.envs[0],
                gymapi.Vec3(float(ee_p[0] + 0.25), float(ee_p[1] - 0.45), float(ee_p[2] + 0.12)),
                gymapi.Vec3(float(ee_p[0] - 0.06), float(ee_p[1]), float(ee_p[2])),
            )
            env.gym.step_graphics(env.sim)
            env.gym.render_all_camera_sensors(env.sim)
            frame = env.gym.get_camera_image(env.sim, env.envs[0], cam, gymapi.IMAGE_COLOR).reshape(720, 1280, 4)
            img = Image.fromarray(frame[:, :, :3])
            draw = ImageDraw.Draw(img)
            draw.rectangle((10, 10, 760, 56), fill=(12, 16, 22))
            draw.text((20, 18), f'a2wz1_hipa.urdf | DAE +90deg X fix | jointGripper = {g_angle:.3f} rad', font=font, fill=(240, 240, 240))
            out_file = run / label
            img.save(out_file)
            outputs[label] = str(out_file)

        (run / 'result.json').write_text(json.dumps({
            'passed': True,
            'link00_transform_max_err_m': link0_err,
            'outputs': outputs,
        }, indent=2) + '\n')
        print(json.dumps({'passed': True, 'link00_err': link0_err, 'outputs': list(outputs.keys())}))
    finally:
        env.gym.destroy_sim(env.sim)


if __name__ == '__main__':
    main()
