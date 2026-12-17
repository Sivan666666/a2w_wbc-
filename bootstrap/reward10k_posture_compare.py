"""Read old frozen and new raw evidence for matched-protocol posture/contact descriptions."""
import os,sys,json,hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import numpy as np
ROOT=Path('/data/zyf/unifp');P='a2wz1-reward10k';BASE=ROOT/'deliveries/a2wz1-physical-rand10k-20261124'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def describe(run):
 cfg=read(run/'effective-config.json');files=sorted(run.glob('raw-*.npz'));blocks=[];bindings={}
 for path in files:
  with np.load(path) as f:blocks.append({k:f[k] for k in ('root','roll_pitch','input_command')})
  bindings[path.name]=sha(path)
 d={k:np.concatenate([x[k] for x in blocks]) for k in blocks[0]};cmd=d['input_command'];score=np.broadcast_to(np.arange(len(cmd))[:,None]>=cfg['warmup'],cmd.shape[:2])
 turn=abs(cmd[...,2])>.2;stop=abs(cmd).max(-1)<.1;roll=(np.linalg.norm(cmd[...,:2],axis=-1)>.1)&~turn
 q=d['root'][...,3:7];q=q/np.linalg.norm(q,axis=-1,keepdims=True);x,y,z,w=np.moveaxis(q,-1,0);gravity_xy=np.stack((2*(x*z-y*w),2*(y*z+x*w)),-1)
 groups={}
 for name,m in [('all',np.ones_like(score)),('stop',stop),('roll',roll),('turn',turn)]:
  m=m&score
  if not m.any():groups[name]={'rows':0};continue
  h=d['root'][...,2][m];rp=d['roll_pitch'][m]
  groups[name]={'rows':int(m.sum()),'base_world_height_mean_m':float(h.mean()),'base_world_height_std_m':float(h.std()),'base_world_height_p05_p95_m':np.quantile(h,[.05,.95]).tolist(),'reward_height_target_m':float(cfg['env']['rewards']['base_height_target']),'abs_height_error_to_own_target_mean_m':float(abs(h-cfg['env']['rewards']['base_height_target']).mean()),'abs_height_error_to_common_0p48_mean_m':float(abs(h-.48).mean()),'roll_RMS_rad':float(np.sqrt(np.mean(rp[:,0]**2))),'pitch_RMS_rad':float(np.sqrt(np.mean(rp[:,1]**2))),'projected_gravity_xy_RMS':float(np.sqrt(np.mean(np.sum(gravity_xy[m]**2,-1))))}
 return {'checkpoint':cfg['model_iteration'],'condition':'sequence' if cfg['sequence'] else cfg['condition'],'seed':cfg['seed'],'run':run.name,'groups':groups,'raw_sha256':bindings}
def key(r):return r['checkpoint'],r['condition'],r['seed']
def main():
 out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
 new=read(ROOT/'runs'/(P+'-pipeline.json'));assert new['completed']
 old=read(BASE/'evidence/a2wz1-physical-rand10k-pipeline.json')
 old_rows=[describe(BASE/'evidence'/Path(n).name) for n in old['evaluations']];new_rows=[describe(Path(n)) for n in new['evaluations']]
 old_detail={key(r):r for r in read(BASE/'results/contact/motion-contact.json')};new_detail={key(r):r for r in read(ROOT/'runs'/(P+'-contact-tables-01/motion-contact.json'))}
 old_main={key(r):r for r in read(BASE/'results/evaluation/per-group.json')};new_main={key(r):r for r in read(ROOT/'runs'/(P+'-tables-01/per-group.json'))}
 old_contact={key(r):r for r in read(BASE/'results/contact/per-group.json')};new_contact={key(r):r for r in read(ROOT/'runs'/(P+'-contact-tables-01/per-group.json'))}
 paired=[]
 for r in new_rows:
  k=key(r);o=next(x for x in old_rows if key(x)==k)
  old_init=BASE/'evidence'/o['run']/'initialization.npz';new_init=ROOT/'runs'/r['run']/'initialization.npz'
  with np.load(old_init) as a,np.load(new_init) as b:
   common=sorted(set(a.files)&set(b.files));equal={name:bool(np.array_equal(a[name],b[name])) for name in common}
   error={name:float(np.max(np.abs(a[name].astype(float)-b[name].astype(float)))) for name in common if a[name].dtype.kind in 'fiu' and a[name].shape==b[name].shape}
  pairing={'same_array':equal,'maximum_abs_difference':error,'old_initialization_sha256':sha(old_init),'new_initialization_sha256':sha(new_init),'scope':'Start state only; future reset/noise/force draws are not paired'}
  paired.append({'initialization_pairing':pairing,'checkpoint' :k[0],'condition':k[1],'seed':k[2],'old_posture':o,'new_posture':r,'old_motion_and_geometry':old_detail[k],'new_motion_and_geometry':new_detail[k],'old_group_metrics':old_contact[k],'new_group_metrics':new_contact[k],'old_wheel_position_body_mean_m':old_main[k]['wheel_position_body_mean_m'],'new_wheel_position_body_mean_m':new_main[k]['wheel_position_body_mean_m']})
 (out/'same-checkpoint-posture-contact.json').write_text(json.dumps(paired,indent=2)+'\n')
 (out/'COVERAGE.json').write_text(json.dumps({'groups':len(paired),'scope':'Matched checkpoint, condition and seed; independent frozen raw arrays, not trajectory paired','height_definition':'world root z as used in the external reward; terrain-relative wheel gap remains in motion/geometry tables','baseline':str(BASE),'source_sha256':sha(__file__)},indent=2)+'\n')
 print('Compared posture and contact evidence for',len(paired),'groups')
if __name__=='__main__':main()
