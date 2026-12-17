"""CPU synthetic regression for the independent evaluation recomputation."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
from bootstrap.full_task_analysis import matrix,longest

def main():
 out=Path(sys.argv[1]);out.mkdir(exist_ok=False);rawdir=out/'synthetic';rawdir.mkdir()
 t,n=100,2;z=lambda d:np.zeros((t,n,d),dtype=np.float32)
 root=z(13);root[...,6]=1.;root[...,2]=.5
 wheel=z(52).reshape(t,n,4,13);wheel[...,6]=1.;wheel[...,2]=.15
 wc=z(12).reshape(t,n,4,3);wc[...,2]=100.;wc[:60,0,0,2]=0.
 done=np.zeros((t,n),bool);done[29,0]=True
 quat=z(4);quat[...,3]=1.;ee=z(3);target=z(3);target[...,0]=.1
 d={'step':np.arange(t),'root':root,'wheel_state':wheel,'wheel_position':wheel[...,:3],'wheel_contact':wc,'done':done,'timeout':np.zeros((t,n),bool),'q':z(23),'dq':z(23),'torques':z(23),'actions':z(22),'input_command':z(3),'base_lin_vel':z(3),'base_ang_vel':z(3),'ee':ee,'target':target,'offset_target':target.copy(),'ee_quat':quat,'target_quat':quat.copy(),'input_prediction':z(12),'input_prediction_truth':z(12)}
 d.update(raw_actions=z(22),wheel_target_rad_s=z(4))
 np.savez_compressed(rawdir/'initialization.npz',motor_strength=np.ones((n,22)),dof_names=np.array(['FL_hip_joint','FL_thigh_joint','FL_calf_joint','FL_wheel_joint','FR_hip_joint','FR_thigh_joint','FR_calf_joint','FR_wheel_joint','RL_hip_joint','RL_thigh_joint','RL_calf_joint','RL_wheel_joint','RR_hip_joint','RR_thigh_joint','RR_calf_joint','RR_wheel_joint']+['joint%d'%i for i in range(1,7)]+['jointGripper']),wheel_indices=np.array([3,11,7,15]),wheel_body_names=np.array(['FL_wheel','FR_wheel','RL_wheel','RR_wheel']))
 d.update(yaw_quat=quat.copy(),force=z(3),force_cmd=z(3),kp=np.ones((t,n,3))*200)
 d['force'][...,0]=20.;d['force_cmd'][...,1]=10.
 d['offset_target']=target+(d['force']+d['force_cmd'])/d['kp']
 d['input_prediction_truth'][1:,...,6:9]=np.where(done[:-1,...,None],0,d['force'][:-1]*.01)
 d['input_prediction']=d['input_prediction_truth'].copy()
 d.update(input_base_quat=quat.copy(),input_force_world=d['input_prediction_truth'][...,6:9]/.01,input_base_force_world=z(3),actual_reset=done.copy(),roll_pitch=z(2),episode_steps=np.broadcast_to(np.arange(t)[:,None]+1,(t,n)).copy())
 d['roll_pitch'][29,0,0]=.9;d['timeout'][29,0]=True
 np.savez_compressed(rawdir/'raw-00100.npz',**d)
 np.savez_compressed(rawdir/'terrain.npz',heightfield=np.zeros((50,50),dtype=np.int16))
 (rawdir/'effective-config.json').write_text(json.dumps({'warmup':0,'steps':t,'dt':.02,'env':{'terrain':{'border_size':1.,'horizontal_scale':.05,'vertical_scale':.005}}}))
 subprocess.run([sys.executable,str(CODE/'bootstrap/full_task_analysis.py'),str(rawdir),str(out/'analysis')],check=True)
 s=json.loads((out/'analysis/summary.json').read_text());assert abs(s['all']['raw_ee_position_vector_RMSE_m']-.1)<1e-6
 assert s['all']['four_wheel_contact_fraction']==.7
 assert abs(s['sustained_low_load']['max_seconds']-.6)<1e-9
 assert s['all']['failures']==1 and s['all']['ended']==1
 assert s['original_protocol']['resets']['reason_combinations_main']=={'roll+timeout':1}
 assert np.allclose(matrix(np.array([[0.,0.,0.,1.]])),np.eye(3)[None])
 (out/'result.json').write_text(json.dumps({'passed':True,'scope':'Synthetic CPU metric/geometry/episode-boundary verification; no robot evaluation'})+'\n')
if __name__=='__main__':main()
