"""Read-only NumPy recomputation of frozen/evaluation raw samples; writes a new analysis dir."""
import os,sys,json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
from bootstrap.eval_metrics import summarize as original_summary,validate_raw as original_validate
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def matrix(q):
 q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12);x,y,z,w=np.moveaxis(q,-1,0)
 return np.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),axis=-1).reshape(q.shape[:-1]+(3,3))
def vertices(p):
 raw=p.read_bytes();n=int.from_bytes(raw[80:84],'little')
 if len(raw)==84+50*n:
  dt=np.dtype([('normal','<f4',3),('v','<f4',(3,3)),('attr','<u2')]);v=np.frombuffer(raw,dt,n,84)['v'].reshape(-1,3).astype(float)
 else:v=np.array([[float(x) for x in l.split()[1:4]] for l in raw.decode().splitlines() if l.strip().startswith('vertex ')])
 v=np.unique(v,axis=0);return v[ConvexHull(v).vertices]
def support(raw,config,terrain,wheel_body_names):
 urdf=CODE/'resources/robots/a2wz1/urdf/a2wz1_stance.urdf';robot=ET.parse(urdf).getroot()
 # Gym loaded body order, as recorded in actual configuration: FL,FR,RL,RR.
 names=tuple(n.split('_')[0] for n in wheel_body_names);body=raw['wheel_state'];R=matrix(body[...,3:7]);bottom=np.empty(body.shape[:3]+(3,));sources={}
 for j,name in enumerate(names):
  c=robot.find("link[@name='%s_wheel']/collision"%name);m=c.find('geometry/mesh');p=(urdf.parent/m.get('filename')).resolve();v=vertices(p)
  assert c.find('origin').get('rpy','0 0 0')=='0 0 0'
  xyz=np.array([float(x) for x in c.find('origin').get('xyz','0 0 0').split()]);v=v*np.array([float(x) for x in m.get('scale','1 1 1').split()])+xyz
  rot=R[:,:,j].reshape(-1,3,3);pos=body[:,:,j,:3].reshape(-1,3);out=np.empty_like(pos)
  for start in range(0,len(pos),2048):
   r=rot[start:start+2048];idx=(r[:,2,:]@v.T).argmin(1);out[start:start+len(r)]=pos[start:start+len(r)]+np.einsum('nij,nj->ni',r,v[idx])
  bottom[:,:,j]=out.reshape(body.shape[:2]+(3,));sources[name]={'mesh_sha256':sha(p),'support_vertices':len(v)}
 cfg=config['env']['terrain'];h=terrain['heightfield'];xy=(bottom[...,:2]+cfg['border_size'])/cfg['horizontal_scale'];ix=np.floor(xy[...,0]).astype(int).clip(0,h.shape[0]-2);iy=np.floor(xy[...,1]).astype(int).clip(0,h.shape[1]-2)
 neighbors=np.stack([h[ix+dx,iy+dy] for dx,dy in [(0,0),(1,0),(0,1),(1,1)]],-1)*cfg['vertical_scale']
 return bottom[...,2]-neighbors.max(-1),bottom[...,2]-neighbors.min(-1),sources

def longest(mask,done,dt=.02):
 count=np.zeros(mask.shape[1:],dtype=int);best=count.copy()
 for t in range(len(mask)):
  if t:count=np.where(done[t-1].reshape(done.shape[1:]+(1,)*(mask.ndim-done.ndim)),0,count)
  count=np.where(mask[t],count+1,0);best=np.maximum(best,count)
 return {'max_seconds':float(best.max()*dt),'p95_env_seconds':float(np.quantile(best,.95)*dt),'per_axis_max_seconds':(best.max(0)*dt).tolist() if best.ndim>1 else None}

def main():
 run=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
 files=sorted(run.glob('raw-*.npz'));assert files
 chunks=[np.load(p) for p in files];raw={k:np.concatenate([c[k] for c in chunks],axis=0) for k in chunks[0].files};cfg=json.loads((run/'effective-config.json').read_text());warm=cfg['warmup'];dt=cfg['dt']
 for key,value in raw.items():
  if value.dtype.kind in 'fc':assert np.isfinite(value).all(),key
 assert len(raw['step'])==cfg['steps'] and np.array_equal(raw['step'],np.arange(cfg['steps']))
 # Independently reconstruct world/yaw compliance and input-observation time alignment.
 rotated=np.einsum('...ij,...j->...i',matrix(raw['yaw_quat']),raw['force_cmd'])
 computed_offset=raw['target']+(raw['force']+rotated)/raw['kp']
 offset_error=float(np.max(np.abs(computed_offset-raw['offset_target'])))
 assert offset_error<1e-4,offset_error
 force_yaw=np.einsum('...ji,...j->...i',matrix(raw['yaw_quat'][:-1]),raw['force'][:-1])*.01
 force_yaw=np.where(raw['done'][:-1,...,None],0.,force_yaw)
 alignment_error=float(np.max(np.abs(force_yaw-raw['input_prediction_truth'][1:,...,6:9])))
 assert alignment_error<1e-5,alignment_error
 initial=np.load(run/'initialization.npz');wheel_body_names=initial['wheel_body_names'].tolist()
 gaplow,gaphigh,sources=support(raw,cfg,np.load(run/'terrain.npz'),wheel_body_names)
 motor=initial['motor_strength']
 wheel_unclipped=raw['actions'][...,12:16]*motor[None,:,12:16]*5.
 target_error=float(np.max(np.abs(np.clip(wheel_unclipped,-100.,100.)-raw['wheel_target_rad_s'])))
 assert target_error<1e-4,target_error
 q=raw['q'];dq=raw['dq'];tau=raw['torques'];cmd=raw['input_command'];contact=raw['wheel_contact'][...,2]>5;done=raw['done'].astype(bool)
 rot=matrix(raw['root'][...,3:7]);wheel_local=np.einsum('...ji,...kj->...ki',rot,raw['wheel_position']-raw['root'][...,:3,None].swapaxes(-1,-2))
 # DOF order from the loaded asset (FL,FR,RL,RR, then six arm joints).
 policy_names=[str(initial['dof_names'][i]).removesuffix('_joint') if hasattr(str,'removesuffix') else str(initial['dof_names'][i])[:-6] for i in initial['wheel_indices']]
 permutation=[policy_names.index(n) for n in wheel_body_names]
 wi=initial['wheel_indices'][permutation];physical_action=raw['actions'][...,12:16][...,permutation]
 score=np.broadcast_to(np.arange(len(cmd))[:,None]>=warm,cmd.shape[:2]);stop=np.max(np.abs(cmd),axis=-1)<.1;turn=np.abs(cmd[...,2])>.2;rolling=(np.linalg.norm(cmd[...,:2],axis=-1)>.1)&~turn
 def describe(mask):
  mask=mask&score
  if not mask.any():return {'rows':0}
  def mean(x):return float(np.mean(x[mask]))
  def rmse(x):return float(np.sqrt(np.mean(np.sum(x[mask]**2,axis=-1))))
  pos=raw['ee']-raw['target'];off=raw['ee']-raw['offset_target'];angle=2*np.arccos(np.clip(np.abs((raw['ee_quat']*raw['target_quat']).sum(-1)),0,1))
  force_error=(raw['input_prediction'][...,6:9]-raw['input_prediction_truth'][...,6:9])/.01
  valid=mask&(np.linalg.norm(raw['input_prediction_truth'][...,6:9],axis=-1)>1e-8)
  result={'rows':int(mask.sum()),'xy_vector_RMSE_m_s':rmse(raw['base_lin_vel'][...,:2]-cmd[...,:2]),'yaw_RMSE_rad_s':float(np.sqrt(np.mean((raw['base_ang_vel'][...,2]-cmd[...,2])[mask]**2))),'raw_ee_position_vector_RMSE_m':rmse(pos),'force_offset_ee_position_vector_RMSE_m':rmse(off),'ee_orientation_angle_RMSE_rad':float(np.sqrt(np.mean(angle[mask]**2))),'ee_position_P95_P99_m':np.quantile(np.linalg.norm(pos,axis=-1)[mask],[.95,.99]).tolist(),'ee_offset_P95_P99_m':np.quantile(np.linalg.norm(off,axis=-1)[mask],[.95,.99]).tolist(),'ee_orientation_P95_rad':float(np.quantile(angle[mask],.95)),'force_vector_RMSE_N':rmse(force_error),'zero_base_force_estimation_RMSE_N':rmse((raw['input_prediction'][...,9:12]-raw['input_prediction_truth'][...,9:12])/.01),'nonzero_force_rows':int(valid.sum()),'nonzero_force_vector_RMSE_N':float(np.sqrt(np.mean(np.sum(force_error[valid]**2,axis=-1)))) if valid.any() else None,'four_wheel_contact_fraction':mean(contact.all(-1)),'per_wheel_contact_fraction':contact[mask].mean(0).tolist(),'wheel_speed_RMS_rad_s':float(np.sqrt(np.mean(dq[...,wi][mask]**2))),'wheel_action_RMS':float(np.sqrt(np.mean(physical_action[mask]**2))),'unclipped_policy_wheel_action_RMS':float(np.sqrt(np.mean(raw['raw_actions'][...,12:16][mask]**2))),'wheel_target_clipped_any_fraction':float(np.mean((np.abs(wheel_unclipped)>100).any(-1)[mask])),'wheel_torque_saturation_axis_fraction':float(np.mean(np.abs(tau[...,wi][mask])>=20-1e-4)),'wheel_position_body_mean_m':wheel_local[mask].mean(0).tolist(),'wheel_support_gap_lower_P50_P95_m':np.quantile(gaplow[mask],[.5,.95],axis=0).tolist(),'failures':int((done&((np.abs(raw['roll_pitch'][...,0])>.8)|(np.abs(raw['roll_pitch'][...,1])>1.))&mask).sum()),'ended':int((done&mask).sum())}
  zero=mask&~valid
  result['zero_force_vector_RMSE_N']=float(np.sqrt(np.mean(np.sum(force_error[zero]**2,axis=-1)))) if zero.any() else None
  return result
 summary={k:describe(m) for k,m in [('all',np.ones_like(score)),('stop',stop),('turn',turn),('roll',rolling)]}
 flags=np.stack((np.zeros_like(done),np.abs(raw['roll_pitch'][...,0])>.8,np.abs(raw['roll_pitch'][...,1])>1.,raw['timeout'].astype(bool)),axis=-1)
 original_data={'step':raw['step'],'done':done,'termination_flags':flags,'actual_reset':raw['actual_reset'],
  'base_lin_vel_body_m_s':raw['base_lin_vel'],'base_ang_vel_body_rad_s':raw['base_ang_vel'],'command_used':cmd,
  'ee_position_world_m':raw['ee'],'ee_raw_target_world_m':raw['target'],'ee_offset_target_world_m':raw['offset_target'],
  'force_pred_yaw_N':raw['input_prediction'][...,6:9]/.01,'force_label_yaw_N':raw['input_prediction_truth'][...,6:9]/.01,
  'base_force_pred_yaw_N':raw['input_prediction'][...,9:12]/.01,'base_force_label_yaw_N':raw['input_prediction_truth'][...,9:12]/.01,
  'force_applied_world_N':raw['force'],'force_cmd_yaw_N':raw['force_cmd'],'base_yaw_quat_xyzw':raw['yaw_quat'],'gripper_stiffness_N_per_m':raw['kp'],
  'observation_base_quat_xyzw':raw['input_base_quat'],'force_world_at_observation_N':raw['input_force_world'],'base_force_world_at_observation_N':raw['input_base_force_world']}
 summary['original_protocol']=original_summary(original_data,warm)
 summary['original_protocol_validation']=original_validate(original_data)
 summary['ended_episode_seconds_mean']=float(raw['episode_steps'][score&done].mean()*dt) if (score&done).any() else None

 wheel_force=raw['wheel_contact'][...,2];low=(wheel_force<=5)&score[...,None]
 summary['independent_contract_checks']={'max_offset_reconstruction_error_m':offset_error,'max_input_force_label_alignment_error_scaled':alignment_error,'max_wheel_target_reconstruction_error_rad_s':target_error}
 summary['sustained_low_load']=longest(low,done);summary['wheel_order']=wheel_body_names
 # Smoothness excludes reset crossings and warmup; command switches remain part of task.
 mask=score[1:]&~done[:-1]
 summary['smoothness']={'world_xy_acc_RMS_m_s2':float(np.sqrt(np.mean(np.sum((np.diff(raw['root'][...,7:9],axis=0)[mask]/dt)**2,axis=-1)))),'body_xy_velocity_change_RMS_m_s2':float(np.sqrt(np.mean(np.sum((np.diff(raw['base_lin_vel'][...,:2],axis=0)[mask]/dt)**2,axis=-1)))),'wheel_speed_delta_RMS_rad_s':float(np.sqrt(np.mean(np.diff(dq[...,wi],axis=0)[mask]**2))),'action_delta_RMS':float(np.sqrt(np.mean(np.diff(raw['actions'],axis=0)[mask]**2)))}
 summary['evidence_limits']=['Net wheel force>5N is a load/contact screen, not a contact-pair sensor.','Geometric support uses exact URDF mesh support against neighboring original height samples; simplified cooked terrain/convex geometry can differ.','All force/torque/state samples are control-boundary values, not physics-substep maxima.','Only one training seed; evaluation seeds are repeated protocols.']
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 (out/'bindings.json').write_text(json.dumps({'run':str(run),'files':{p.name:sha(p) for p in files+[run/'effective-config.json',run/'terrain.npz',run/'initialization.npz']},'meshes':sources,'source_sha256':sha(__file__)},indent=2)+'\n')
 np.savez_compressed(out/'contact-diagnostics.npz',support_gap_lower=gaplow,support_gap_upper=gaphigh,contact=contact,done=done)
 print(json.dumps(summary['all']))
if __name__=='__main__':main()
