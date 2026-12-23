"""Conservative gripper goal clearance against the actual static terrain mesh.

A sphere in EE coordinates encloses closed PiPER gripper collision geometry
(including both fingers), not the wrist or the rest of the arm. The unsigned
closest-triangle query checks risers/slopes as well as horizontal ground. A down
ray additionally rejects buried goals and missing terrain; mesh sign is not used
because terrain meshes need not be watertight.
"""
import torch
import warp as wp
from isaaclab.utils.math import quat_apply

GRIPPER_CENTER = (-.038, 0., 0.)
GRIPPER_RADIUS = .10
TERRAIN_MARGIN = .03

@wp.kernel(enable_backward=False)
def _sphere_clearance(mesh: wp.uint64, centers: wp.array(dtype=wp.vec3),
                      exclusion_radius: float, valid: wp.array(dtype=wp.int32)):
    i=wp.tid();p=centers[i]
    origin=p+wp.vec3(0.,0.,20.)
    hit=wp.mesh_query_ray(mesh,origin,wp.vec3(0.,0.,-1.),1000.)
    near=wp.mesh_query_point_no_sign(mesh,p,exclusion_radius)
    ok=int(0)
    if hit.result and hit.t>20. and not near.result:
        ok=1
    valid[i]=ok

class TerrainGoalFilter:
    def __init__(self,env):self.env=env
    def valid(self,position_w,orientation_w):
        if position_w.shape[0]==0:return torch.empty(0,dtype=torch.bool,device=position_w.device)
        offset=position_w.new_tensor(GRIPPER_CENTER).expand_as(position_w)
        centers=(position_w+quat_apply(orientation_w,offset)).contiguous()
        scanner=self.env.scene['height_scanner']
        mesh=scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
        result=torch.zeros(len(centers),dtype=torch.int32,device=centers.device)
        wp.launch(_sphere_clearance,dim=len(centers),inputs=[mesh.id,
            wp.from_torch(centers,dtype=wp.vec3),GRIPPER_RADIUS+TERRAIN_MARGIN,
            wp.from_torch(result,dtype=wp.int32)],device=mesh.device)
        # Warp and Torch interoperate on the same device stream. Explicit sync
        # matches the native raycast wrapper and avoids cross-stream ambiguity.
        wp.synchronize_device(mesh.device)
        return result.bool() & torch.isfinite(position_w).all(-1) & torch.isfinite(orientation_w).all(-1)
