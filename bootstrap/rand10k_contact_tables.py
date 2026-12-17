"""Final descriptive tables and low-load event evidence from completed raw evaluations."""
import os, sys, json, csv, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path('/data/zyf/unifp')


def longest_event(mask, done):
    counts = np.zeros(mask.shape[1:], dtype=int)
    best = (0, 0, 0, 0)
    for t in range(len(mask)):
        if t:
            counts = np.where(done[t-1, :, None], 0, counts)
        counts = np.where(mask[t], counts + 1, 0)
        n = int(counts.max())
        if n > best[0]:
            env, wheel = np.unravel_index(counts.argmax(), counts.shape)
            best = (n, t-n+1, int(env), int(wheel))
    return best


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
    pipeline = json.loads((ROOT/'runs/a2wz1-physical-rand10k-pipeline.json').read_text())
    rows, details, events = [], [], []
    worst = None
    for run_name, analysis_name in zip(pipeline['evaluations'], pipeline['analyses']):
        run, analysis = Path(run_name), Path(analysis_name)
        cfg = json.loads((run/'effective-config.json').read_text())
        summary = json.loads((analysis/'summary.json').read_text())
        original = summary['original_protocol']
        def value(name, bucket='all'):
            return original['metrics'][name][bucket]['vector_rmse']
        row = dict(run=run.name, checkpoint=cfg['model_iteration'], condition='sequence' if cfg['sequence'] else cfg['condition'], seed=cfg['seed'],
            xy=value('base_xy_m_s'), yaw=value('base_yaw_rad_s'), raw_position=value('ee_raw_m'),
            offset_position=value('ee_offset_m'), orientation=summary['all']['ee_orientation_angle_RMSE_rad'],
            force_all=value('gripper_force_est_N'), force_zero=value('gripper_force_est_N','zero_external'),
            force_nonzero=value('gripper_force_est_N','nonzero_external'),
            four_load_percent=100*summary['all']['four_wheel_contact_fraction'],
            failures=summary['all']['failures'], endings=summary['all']['ended'],
            longest_low_load_s=summary['sustained_low_load']['max_seconds'],
            wheel_speed_rms=summary['all']['wheel_speed_RMS_rad_s'],
            wheel_target_clip_percent=100*summary['all']['wheel_target_clipped_any_fraction'],
            wheel_torque_saturation_percent=100*summary['all']['wheel_torque_saturation_axis_fraction'])
        rows.append(row)
        keys = ['root','wheel_contact','commands','force','done','timeout','episode_steps','q','dq']
        blocks = [np.load(p) for p in sorted(run.glob('raw-*.npz'))]
        data = {k:np.concatenate([b[k] for b in blocks],axis=0) for k in keys}
        for b in blocks: b.close()
        initial = np.load(run/'initialization.npz')
        leg_ids = [i for i,n in enumerate(initial['dof_names']) if any('_'+s+'_joint' in n for s in ('hip','thigh','calf'))]
        diag = np.load(analysis/'contact-diagnostics.npz')
        lo, hi = diag['support_gap_lower'], diag['support_gap_upper']
        scored = np.broadcast_to(np.arange(len(lo))[:,None]>=cfg['warmup'],lo.shape[:2])
        done = data['done'].astype(bool)
        foot_force = data['wheel_contact'][...,2]
        d = dict(run=run.name, checkpoint=cfg['model_iteration'], condition=row['condition'], seed=row['seed'],
            per_wheel_load_percent=100*np.mean(foot_force[scored]>5,axis=0),
            four_wheel_gap_upper_le_2cm_percent=100*np.mean((hi[scored]<=.02).all(-1)),
            geometric_gap_above_2cm_axis_percent=100*np.mean(lo[scored]>.02),
            geometric_gap_above_2cm_after_age1s_axis_percent=100*np.mean(lo[scored & (data['episode_steps']>=50)]>.02),
            leg_velocity_rms=float(np.sqrt(np.mean(data['dq'][...,leg_ids][scored]**2))),
            leg_default_deviation_rms=float(np.sqrt(np.mean((data['q'][...,leg_ids]-initial['default_q'][:,leg_ids])[scored]**2))),
            ended_episode_seconds_mean=summary['ended_episode_seconds_mean'],
            regimes={k:summary[k] for k in ('roll','turn','stop')}, smoothness=summary['smoothness'])
        for k,v in list(d.items()):
            if isinstance(v,np.ndarray): d[k]=v.tolist()
        details.append(d)
        for kind, mask in [('low_load',(foot_force<=5)&scored[...,None]),
                           ('geometric_lift',(lo>.02)&scored[...,None]&(data['episode_steps']>=50)[...,None])]:
            n,t,env,wheel = longest_event(mask,done)
            if n==0: continue
            sl=slice(t,t+n)
            body_name=str(initial['wheel_body_names'][wheel])
            prefix=body_name.split('_')[0]
            joint_ids=[i for i,name in enumerate(initial['dof_names']) if str(name).startswith(prefix+'_') and '_wheel_' not in str(name)]
            event=dict(run=run.name,kind=kind,duration_s=n*.02,start_s=t*.02,end_s=(t+n)*.02,
                env_id=env,wheel=body_name,episode_age_start_s=float(data['episode_steps'][t,env]*.02),
                mean_command=data['commands'][sl,env,:3].mean(0).tolist(),
                external_force_max_N=float(np.linalg.norm(data['force'][sl,env],axis=-1).max()),
                mean_vertical_wheel_force_N=float(foot_force[sl,env,wheel].mean()),
                geometric_gap_lower_range_m=[float(lo[sl,env,wheel].min()),float(lo[sl,env,wheel].max())],
                geometric_gap_upper_range_m=[float(hi[sl,env,wheel].min()),float(hi[sl,env,wheel].max())],
                leg_joint_excursion_rad=np.ptp(data['q'][sl,env][:,joint_ids],axis=0).tolist(),
                root_xy_displacement_m=float(np.linalg.norm(data['root'][t+n-1,env,:2]-data['root'][t,env,:2])))
            events.append(event)
            if kind=='low_load' and (worst is None or n>worst[0]):
                start=max(cfg['warmup'],t-50);end=min(len(lo),t+n+50)
                worst=(n,event,np.arange(start,end)*.02,foot_force[start:end,env,wheel].copy(),lo[start:end,env,wheel].copy(),hi[start:end,env,wheel].copy(),data['commands'][start:end,env,:3].copy())
    aggregates={}
    numeric=['xy','yaw','raw_position','offset_position','orientation','force_all','force_zero','force_nonzero','four_load_percent','wheel_speed_rms','wheel_torque_saturation_percent']
    for condition in ('noforce','force'):
        subset=[r for r in rows if r['condition']==condition and r['checkpoint']==10000]
        aggregates[condition]={}
        for k in numeric:
            values=[r[k] for r in subset if r[k] is not None]
            aggregates[condition][k]={'mean':float(np.mean(values)),'sd':float(np.std(values,ddof=1))} if values else None
        aggregates[condition]['failures']=sum(r['failures'] for r in subset)
        aggregates[condition]['endings']=sum(r['endings'] for r in subset)
    (out/'aggregate.json').write_text(json.dumps(aggregates,indent=2)+'\n')
    (out/'per-group.json').write_text(json.dumps(rows,indent=2)+'\n')
    (out/'motion-contact.json').write_text(json.dumps(details,indent=2)+'\n')
    (out/'events.json').write_text(json.dumps(events,indent=2)+'\n')
    with (out/'per-group.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fields=[('xy','XY velocity RMSE (m/s)'),('yaw','Yaw-rate RMSE (rad/s)'),('offset_position','Force-offset EE position RMSE (m)'),('orientation','EE orientation angle RMSE (rad)'),('force_all','External-force estimate RMSE (N)'),('four_load_percent','All four wheels Fz >5N (%)')]
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,(key,label) in zip(axes.flat,fields):
        means=[aggregates[c][key]['mean'] for c in ('noforce','force')];sds=[aggregates[c][key]['sd'] for c in ('noforce','force')]
        ax.bar(['No force','Force'],means,yerr=sds,capsize=4,color=['#4477aa','#cc6677']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
    fig.suptitle('M10000 policy: mean and sample SD over three evaluation seeds');fig.tight_layout();fig.savefig(out/'final-metrics.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(16,6))
    x=np.arange(4)
    for off,c,color in [(-.18,'noforce','#4477aa'),(.18,'force','#cc6677')]:
        arr=np.array([d['per_wheel_load_percent'] for d in details if d['condition']==c and d['checkpoint']==10000]);axes[0].bar(x+off,arr.mean(0),.36,label=c,color=color)
    axes[0].set(xticks=x,xticklabels=['FL','FR','RL','RR'],ylabel='Fz >5N samples (%)');axes[0].legend();axes[0].grid(axis='y',alpha=.2)
    axes[1].bar(['M'+str(r['checkpoint'])+' '+r['condition']+' s'+str(r['seed']) for r in rows], [r['longest_low_load_s'] for r in rows],color='#888888');axes[1].tick_params(axis='x',rotation=40);axes[1].set_ylabel('Longest scored low-load interval (s)');axes[1].grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'wheel-load.png',dpi=160);plt.close(fig)
    if worst:
        n,e,t,f,lo,hi,cmd=worst;fig,axes=plt.subplots(3,1,figsize=(11,7),sharex=True)
        axes[0].plot(t,f);axes[0].axhline(5,color='red',ls='--');axes[0].set_ylabel('Wheel Fz (N)')
        axes[1].fill_between(t,lo,hi,alpha=.3);axes[1].plot(t,lo,label='lower bound');axes[1].plot(t,hi,ls='--',label='upper bound');axes[1].legend();axes[1].axhline(.02,color='red',ls='--');axes[1].set_ylabel('Mesh / heightfield gap (m)')
        for i,label in enumerate(['vx','vy','yaw']):axes[2].plot(t,cmd[:,i],label=label)
        axes[2].legend();axes[2].set(xlabel='Simulation time (s)',ylabel='Command')
        for ax in axes:ax.axvspan(e['start_s'],e['end_s'],color='orange',alpha=.12);ax.grid(alpha=.2)
        fig.suptitle(e['run']+' | env%d %s'%(e['env_id'],e['wheel']));fig.tight_layout();fig.savefig(out/'longest-low-load.png',dpi=160);plt.close(fig)
    print(json.dumps({'aggregate':aggregates,'events':events,'details':[{k:d[k] for k in ['run','four_wheel_gap_upper_le_2cm_percent','geometric_gap_above_2cm_axis_percent','geometric_gap_above_2cm_after_age1s_axis_percent','leg_velocity_rms']} for d in details]}))

if __name__=='__main__': main()
