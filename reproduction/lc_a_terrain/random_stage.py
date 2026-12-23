"""Evaluate every LC case on every terrain family with a fixed terrain level."""
import torch
from force_control import random_eval as stage_eval
from .config import ee_ground_height as ground_height, PROPORTIONS

COLUMNS = (0, 12, 14, 16, 17, 18, 19)


from .heading_pose import GroundPoseCommand, ORIENTATION_PROFILE
from isaaclab.utils.math import quat_from_euler_xyz

class EvalGroundPose(GroundPoseCommand):
    """Random EE v1 shared heading schedule; infeasible cases are flagged, not resampled."""
    def _resample_command(self,env_ids):self._update_command()
    def _update_command(self):
        if not hasattr(self,'random_ee'):
            import os,numpy as np
            with np.load(os.environ['RANDOM_EE_SCHEDULE']) as seq:
                self.random_ee=torch.as_tensor(seq['targets'][:,seq['index']],device=self.device)
            assert self.random_ee.shape==(1500,self.num_envs,6)
        row=self.random_ee[getattr(stage_eval,'ee_next_step',0)]
        self.pose_command[:,:2]=row[:,:2]
        self.height_relative[:]=row[:,2]
        self.pose_command[:,2]=row[:,2]+ground_height(self._env)
        self.heading_orientation[:]=quat_from_euler_xyz(*row[:,3:].unbind(-1))
        self.valid_target[:]=self._candidate_valid(self.all_ids,self.pose_command[:,:3],self.world_orientation)
        self.pose_command[:,3:]=self.command[:,3:]


def configure(cfg):
    for name,term in cfg.scene.terrain.terrain_generator.sub_terrains.items():
        term.proportion=PROPORTIONS[name]
    original = list(stage_eval.cases_for(cfg))
    cfg.evaluation_cases = [(terrain + '/' + case[0], *case[1:])
                        for terrain in PROPORTIONS for case in original]
    cfg = stage_eval.configure(cfg)
    cfg.commands.ee_pose.class_type = EvalGroundPose
    cfg.curriculum.terrain_levels = None
    return cfg


def set_origins(env):
    terrain = env.scene.terrain
    per_terrain = len(stage_eval.cases_for(env.cfg)) * stage_eval.PER_CASE // len(COLUMNS)
    terrain.terrain_levels.fill_(3)
    terrain.terrain_types[:] = torch.tensor(COLUMNS, device=env.device).repeat_interleave(per_terrain)
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]


def evaluate(env, model, out, checkpoint, steps):
    summary = stage_eval.evaluate(env, model, out, checkpoint, steps)
    summary.update(terrain_families=list(PROPORTIONS), fixed_terrain_level=3,
                   terrain_columns=list(COLUMNS), terrain_env_count=env.num_envs,
                   protocol=summary['protocol']+'; repeated on each of 7 terrain families; level3; scan_mean187_v1 target Z; heading_direction_rpy_v1: final prescribed heading RPY; yaw follows base, horizontal roll/pitch; gripper terrain clearance',
                   orientation_metric='world quaternion error against live base-yaw-following target; legacy field names retained', ee_orientation_profile=ORIENTATION_PROFILE)
    summary['protocol']='random_ee_v1; EE seed 20261216, paired step changes 3-5s; environment and direct force seed 20261127; 7 terrain families level 3; 8-12s velocity ramp, 14-22s pulling'
    summary.pop('recovery_definition',None)
    for case in summary['cases']:
        case.pop('pull_response',None)
        case['case']=case['case'].replace('low_ee','stand2').replace('pitch_ee','stand3')
        case['command']=['random_ee_v1']+list(case['command'][3:])
    import json
    from pathlib import Path
    (Path(out) / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary
