#!/usr/bin/env python3
import os,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bootstrap.eval_metrics import vector_stats,offset_target,summarize
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
# A 90-degree yaw maps +x command force to +world-y, then divides by N/m.
q=np.array([[0,0,np.sqrt(.5),np.sqrt(.5)]])
r=offset_target(np.array([[1.,2.,3.]]),np.array([[2.,0.,0.]]),np.array([[4.,0.,0.]]),q,np.array([[2.,4.,8.]]))
np.testing.assert_allclose(r,[[2.,3.,3.]],rtol=0,atol=1e-12)
pred_scaled=np.array([[[.03,.04,0.]]]);prediction_N=pred_scaled/.01
v=vector_stats(prediction_N,np.ones((1,1),bool));assert v['vector_rmse']==5 and v['mean_l2']==5
assert vector_stats(prediction_N,np.zeros((1,1),bool))['vector_rmse'] is None
T,E=4,2
z=lambda d:np.zeros((T,E,d),np.float32)
d={'step':np.arange(T),'done':np.zeros((T,E),bool),'termination_flags':np.zeros((T,E,4),bool),
   'force_label_yaw_N':z(3),'force_applied_world_N':z(3),'force_cmd_yaw_N':z(3),
   'command_used':z(3),'base_lin_vel_body_m_s':z(3),'base_ang_vel_body_rad_s':z(3),
   'ee_position_world_m':z(3),'ee_raw_target_world_m':z(3),'ee_offset_target_world_m':z(3),
   'force_pred_yaw_N':z(3),'base_force_pred_yaw_N':z(3),'base_force_label_yaw_N':z(3)}
d['force_label_yaw_N'][2,0,0]=1;d['force_pred_yaw_N'][2,0,0]=3
# Terminal error is retained rather than replaced by the reset position.
d['done'][2,0]=1;d['termination_flags'][2,0,1]=1;d['ee_position_world_m'][2,0,0]=8
s=summarize(d,warmup_steps=2)
assert s['exposure']['samples_main']==4 and s['resets']['roll']==1
assert s['metrics']['ee_raw_m']['all']['vector_rmse']==4
assert s['metrics']['gripper_force_est_N']['nonzero_external']['vector_rmse']==2
assert s['metrics']['base_force_est_N']['nonzero_external']['n']==0
print(json.dumps({'status':'PASS','checks':['yaw-frame rotation and nonuniform stiffness units',
 'scaled decoder output converted to N','vector RMSE and empty bucket',
 'warmup exclusion and terminal sample inclusion','force-time bucket alignment']}))
