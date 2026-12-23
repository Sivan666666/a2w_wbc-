"""Evaluate every LC case on every terrain family with a fixed terrain level."""
import torch
from force_control import stage_eval
from .config import ee_ground_height as ground_height, PROPORTIONS

COLUMNS = (0, 12, 14, 16, 17, 18, 19)


from .heading_pose import GroundPoseCommand, ORIENTATION_PROFILE
from isaaclab.utils.math import quat_from_euler_xyz

class EvalGroundPose(GroundPoseCommand):
    """Prescribed final heading-pitch schedule; infeasible cases are flagged, not resampled."""
    def _resample_command(self,env_ids):self._update_command()
    def _update_command(self):
        import math
        a=stage_eval.alpha()
        ground=ground_height(self._env)
        for j,(_,x,z,pitch,_,_,_) in enumerate(stage_eval.cases_for(self._env.cfg)):
            sl=slice(j*stage_eval.PER_CASE,(j+1)*stage_eval.PER_CASE)
            self.pose_command[sl,:3]=self.pose_command.new_tensor([.6+(x-.6)*a,0.,.5+(z-.5)*a])
            self.height_relative[sl]=.5+(z-.5)*a
            angles=torch.zeros(stage_eval.PER_CASE,3,device=self.device)
            angles[:,1]=math.radians(pitch)*a
            self.heading_orientation[sl]=quat_from_euler_xyz(*angles.unbind(-1))
        self.pose_command[:,2]+=ground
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
    import json
    from pathlib import Path
    (Path(out) / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary
