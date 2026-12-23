"""H2: fit observed one-step motion with an action/state term and a force coefficient.
No response-model finite differences, extra force, extra simulation or matrix labels.
The learned coefficient is observational/conditional, not a certified causal Jacobian.
"""
import torch
from .response import SPEC as RESPONSE_SPEC,rotation_error_sq
PROFILE='h2_observed_force_affine_one_step_v1'
SPEC=dict(profile=PROFILE,horizon_steps=1,dt=.02,matrix_shape=[12,3],force_scale_N=20.,
 force='mean of four actually applied world-force substeps, rotated into fixed start base-yaw frame',
 action='executed raw 23-D policy action, training-only baseline input',
 target='observed next-step base velocity/rotation and EE position/rotation; same frames as original Response',
 reconstruction='normalized_motion = baseline(h,action) + matrix(fused) @ (actual_force / 20N)',
 baseline='850+23 -> 256 -> 128 -> 12; no explicit force input',matrix='128 -> 128 -> 36',
 loss='four original Response groups MSE/shortest-rotation, equal weights; coefficient 1',
 matrix_regularization=1e-4,original_response_loss_unchanged=True,
 invalid='reset/timeout or missing physical substep force; no synthetic force targets',
 force_truth_actor_input=False,future_truth_actor_input=False,extra_simulation_steps=0,
 label_source='actual main-rollout motion, not Response predictions',
 interpretation='conditional force-response coefficient; observational non-identifiability is not removed')

def specification(encoded):
 return dict(SPEC,actor_feature='matrix_encoder_32' if encoded else 'fused_only',
             actor_input_dim=1019 if encoded else 987,encoder=[36,64,32] if encoded else None)

def component_scale():
 position=sum(w/s**2 for w,s in zip(RESPONSE_SPEC['position_kernel_weights'],RESPONSE_SPEC['position_stds']))/sum(RESPONSE_SPEC['position_kernel_weights'])
 return torch.tensor([2.,2.,1.,1.,1.,1.,position**.5,position**.5,position**.5,1.,1.,1.])

def observed_motion_loss(pred,target,valid):
 pred=torch.where(valid[:,None],pred,torch.zeros_like(pred))
 target=torch.where(valid[:,None],target,torch.zeros_like(target))
 dv=pred[:,:3]-target[:,:3];dp=pred[:,6:9]-target[:,6:9]
 sc=component_scale().to(pred)
 values=torch.stack(((dv*sc[:3]).square().mean(-1),rotation_error_sq(pred[:,3:6],target[:,3:6])/3,
                     (dp*sc[6:9]).square().mean(-1),rotation_error_sq(pred[:,9:12],target[:,9:12])/3),-1)
 groups=(values*valid[:,None]).sum(0)/valid.sum().clamp_min(1)
 return groups.mean(),dict(zip(['h2_velocity_mse','h2_base_rotation_mse','h2_ee_position_mse','h2_ee_rotation_mse'],groups.unbind()))
