"""Checkpoint curves and descriptive system-condition comparison; no additional simulation."""
import os,sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/data/zyf/unifp')
BASE=ROOT/'deliveries/a2wz1-physical-rand10k-20261124'

def stats(v):return {'mean':float(np.mean(v)),'sd':float(np.std(v,ddof=1)) if len(v)>1 else None}
def main():
 out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
 p=json.loads((ROOT/'runs/a2wz1-reward10k-pipeline.json').read_text());assert p['completed'] and len(p['evaluations'])==15
 rows=[];samples=[]
 for r,a in zip(p['evaluations'],p['analyses']):
  run=Path(r);summary=json.loads((Path(a)/'summary.json').read_text());cfg=json.loads((run/'effective-config.json').read_text());orig=summary['original_protocol']
  def metric(n,b='all'):return orig['metrics'][n][b]['vector_rmse']
  row=dict(run=run.name,checkpoint=cfg['model_iteration'],force_training=cfg['model_has_force_training'],condition='sequence' if cfg['sequence'] else cfg['condition'],seed=cfg['seed'],
   xy=metric('base_xy_m_s'),yaw=metric('base_yaw_rad_s'),raw_position=metric('ee_raw_m'),offset_position=metric('ee_offset_m'),orientation=summary['all']['ee_orientation_angle_RMSE_rad'],
   force_all=metric('gripper_force_est_N'),force_zero=metric('gripper_force_est_N','zero_external'),force_nonzero=metric('gripper_force_est_N','nonzero_external'),
   four_load_percent=100*summary['all']['four_wheel_contact_fraction'],low_load_max_s=summary['sustained_low_load']['max_seconds'],failures=summary['all']['failures'],endings=summary['all']['ended'],
   wheel_speed_rms=summary['all']['wheel_speed_RMS_rad_s'],wheel_torque_saturation_percent=100*summary['all']['wheel_torque_saturation_axis_fraction'],
   wheel_position_body_mean_m=summary['all']['wheel_position_body_mean_m'],regimes={k:summary[k] for k in ('roll','turn','stop')},smoothness=summary['smoothness'])
  rows.append(row)
  ss=json.loads((run/'randomization-samples.json').read_text())['samples']
  arr=np.array([[x['actual_mass'][x['base_index']]/x['nominal_mass'][x['base_index']],x['actual_mass'][x['gripper_index']]/x['nominal_mass'][x['gripper_index']],*(np.array(x['actual_base_com'])-x['nominal_base_com']),x['requested_friction']] for x in ss])
  assert (arr[:,:2]>=.9-1e-6).all() and (arr[:,:2]<=1.1+1e-6).all() and (np.abs(arr[:,2:4])<=.05+1e-6).all() and (np.abs(arr[:,4])<=.01+1e-6).all()
  assert (arr[:,5]>=.5-1e-6).all() and (arr[:,5]<=1.2+1e-6).all()
  samples.append({'run':run.name,'n':len(ss),'min':arr.min(0).tolist(),'max':arr.max(0).tolist(),'mean':arr.mean(0).tolist()})
 fields=['xy','yaw','raw_position','offset_position','orientation','force_all','force_zero','force_nonzero','four_load_percent','wheel_speed_rms','wheel_torque_saturation_percent']
 agg={}
 for cond in ('noforce','force'):
  rr=[r for r in rows if r['checkpoint']==10000 and r['condition']==cond]
  assert len(rr)==3
  agg[cond]={k:stats([r[k] for r in rr if r[k] is not None]) if any(r[k] is not None for r in rr) else None for k in fields}
  agg[cond].update(failures=sum(r['failures'] for r in rr),endings=sum(r['endings'] for r in rr))
 old=json.loads((BASE/'results/evaluation/aggregate-m10000.json').read_text())
 (out/'aggregate-m10000.json').write_text(json.dumps(agg,indent=2)+'\n')
 (out/'baseline-readonly.json').write_text(json.dumps({'path':str(BASE),'aggregate_sha256':hashlib.sha256((BASE/'results/evaluation/aggregate-m10000.json').read_bytes()).hexdigest(),'aggregate':old,'scope':'New and old M10000; reward-group adaptation with unchanged environment, descriptive system comparison, not single-factor causal A/B'},indent=2)+'\n')
 old_rows=json.loads((BASE/'results/evaluation/per-group.json').read_text())
 comparisons=[]
 for row in rows:
  prior=next(r for r in old_rows if (r['checkpoint'],r['condition'],r['seed'])==(row['checkpoint'],row['condition'],row['seed']))
  comparisons.append({'checkpoint':row['checkpoint'],'condition':row['condition'],'seed':row['seed'],'old_run':prior['run'],'new_run':row['run'],'metrics':{k:{'old':prior[k],'new':row[k],'delta':row[k]-prior[k] if row[k] is not None and prior[k] is not None else None} for k in fields+['low_load_max_s','failures','endings']}})
 (out/'same-checkpoint-comparison.json').write_text(json.dumps(comparisons,indent=2)+'\n')
 (out/'per-group.json').write_text(json.dumps(rows,indent=2)+'\n');(out/'randomization-ranges.json').write_text(json.dumps(samples,indent=2)+'\n')
 simple=['run','checkpoint','force_training','condition','seed',*fields,'low_load_max_s','failures','endings']
 with (out/'per-group.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=simple);w.writeheader();w.writerows({k:r[k] for k in simple} for r in rows)
 plot_fields=[('xy','XY velocity RMSE (m/s)'),('yaw','Yaw-rate RMSE (rad/s)'),('offset_position','EE offset position RMSE (m)'),('orientation','EE orientation RMSE (rad)'),('force_all','Force estimate RMSE all (N)'),('four_load_percent','Four wheels Fz>5N (%)')]
 fig,axes=plt.subplots(2,3,figsize=(12,7))
 for ax,(key,label) in zip(axes.flat,plot_fields):
  for cond,color in [('noforce','#4477aa'),('force','#cc6677')]:
   rr=sorted([r for r in rows if r['seed']==1 and r['condition']==cond],key=lambda r:r['checkpoint'])
   ax.plot([r['checkpoint'] for r in rr],[r[key] for r in rr],'-o',label=cond,color=color)
  ax.axvline(8000,ls='--',color='gray');ax.set(xlabel='Checkpoint updates',ylabel=label);ax.grid(alpha=.2)
 axes[0,0].legend();fig.suptitle('Seed1 checkpoint progression; M<=8000 has no force-training exposure');fig.tight_layout();fig.savefig(out/'checkpoints.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(2,3,figsize=(12,7))
 for ax,(key,label) in zip(axes.flat,plot_fields):
  vals=[old[c][key]['mean'] for c in ('noforce','force')]+[agg[c][key]['mean'] for c in ('noforce','force')]
  sd=[old[c][key]['sd'] for c in ('noforce','force')]+[agg[c][key]['sd'] for c in ('noforce','force')]
  ax.bar(['Old10k\nNoF','Old10k\nForce','New10k\nNoF','New10k\nForce'],vals,yerr=sd,capsize=3,color=['#aaaacc','#ccaaaa','#4477aa','#cc6677']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
 fig.suptitle('Same update budget and environment; reward-group adaptation; trajectories not paired');fig.tight_layout();fig.savefig(out/'system-comparison.png',dpi=160);plt.close(fig)
 print(json.dumps(agg))
if __name__=='__main__':main()
