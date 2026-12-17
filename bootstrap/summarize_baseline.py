#!/usr/bin/env python3
"""Read completed/stopped baseline artifacts on CPU; emit independent-checkable tables."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def dump(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def lines(path):return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import torch
    torch.set_num_threads(2)
    from bootstrap.baseline_audit import finite_tree
    from bootstrap.verify_resume import compare
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    args.output.mkdir(exist_ok=False)
    suite=json.loads((args.suite/'suite.json').read_text())
    assert suite['state']!='running'
    all_metrics=[];all_resources=[];all_checkpoints=[];all_forces=[];scalar_rows=[];cloud=[]
    attempt_resources=[];initial_states=[]
    for attempt in suite['attempts']:
        run=Path(attempt['run'])
        config=json.loads((run/'effective-config.json').read_text())
        assert config['env']['env']['num_envs']==4096 and config['train']['seed']==1
        assert config['env']['commands']['force_start_step']==8000
        assert config['train']['runner']['num_steps_per_env']==24
        assert config['train']['runner']['save_interval']==200
        metrics=lines(run/'training-metrics.jsonl');all_metrics.extend(metrics)
        assert all(all(m['finite'].values()) for m in metrics)
        resources=lines(run/'resource-samples.jsonl');all_resources.extend(resources)
        pid=str(json.loads((run/'pid.json').read_text())['pid'])
        attempt_resources.append({'run':str(run),'gpu_uuid':json.loads((run/'launch.json').read_text())['gpu_uuid'],
            'pid':pid,'own_process_peak_mib':max((r.get('process_memory_mib',{}).get(pid,0) for r in resources),default=0)})
        before=torch.load(run/'training-state-before.pt',map_location='cpu')
        assert finite_tree(before)
        initial_states.append({'run':str(run),'start_completed_updates':before['iter'],
            'start_global_steps':before['training_state']['global_steps'],'resume_checkpoint':config['resume_checkpoint'],
            'snapshot_sha256':sha(run/'training-state-before.pt')})
        for cp in sorted((run/'train').glob('*/model_*.pt')):
            obj=torch.load(cp,map_location='cpu')
            assert obj['checkpoint_version']==2 and obj['history_complete'] is True
            assert obj['iter']==int(cp.stem.split('_')[-1])
            assert obj['training_state']['global_steps']==1+24*obj['iter']
            assert obj['training_state']['tot_timesteps']==4096*24*obj['iter']
            flags={key:finite_tree(obj[key]) for key in ['model_state_dict','optimizer_state_dict',
                    'estimator_optimizer_state_dict','training_state']}
            assert all(flags.values()),str(cp)
            all_checkpoints.append({'file':str(cp),'sha256':sha(cp),'completed_updates':obj['iter'],
                'global_steps':obj['training_state']['global_steps'],'finite':flags,'bytes':cp.stat().st_size})
        if (run/'training-state-after.pt').exists():
            after=torch.load(run/'training-state-after.pt',map_location='cpu')
            final=next((run/'train').glob('*/model_%d.pt'%after['iter']))
            saved=torch.load(final,map_location='cpu');compare({k:saved[k] for k in after},after)
        if config['resume_checkpoint']:
            before=torch.load(run/'training-state-before.pt',map_location='cpu')
            saved=torch.load(config['resume_checkpoint'],map_location='cpu')
            compare({k:saved[k] for k in before},before)
        for event in lines(run/'force-evidence/submissions.jsonl'):
            raw=run/'force-evidence'/event['file']
            obj=torch.load(raw,map_location='cpu');forces=obj['forces_world']
            assert bool(torch.isfinite(forces).all())
            nonzero=int((forces.norm(dim=-1)>0).sum())
            assert nonzero==event['nonzero_body_vectors']
            assert event['apply_returned_normally'] and event['simulate_returned_normally']
            assert event['apply_return']!='False'
            event.update(raw_file=str(raw),sha256=sha(raw),
                nonzero_gripper_vectors=int((forces[:,obj['gripper_idx']].norm(dim=-1)>0).sum()))
            all_forces.append(event)
        for folder in (run/'train').glob('*'):
            if not folder.is_dir():continue
            events=EventAccumulator(str(folder),size_guidance={'scalars':0});events.Reload()
            for tag in events.Tags()['scalars']:
                for e in events.Scalars(tag):
                    scalar_rows.append({'run':run.name,'tag':tag,'step':e.step,'value':e.value,'wall_time':e.wall_time})
        if (run/'swanlab.json').exists():cloud.append(json.loads((run/'swanlab.json').read_text()))
    def table(name,rows):
        if rows:
            with (args.output/name).open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    all_checkpoints.sort(key=lambda c:(c['completed_updates'],c['file']))
    table('tensorboard-scalars.csv',scalar_rows)
    table('checkpoint-table.csv',[{k:c[k] for k in ['file','sha256','completed_updates','global_steps','bytes']} for c in all_checkpoints])
    dump(args.output/'checkpoint-audit.json',all_checkpoints)
    dump(args.output/'force-audit.json',all_forces)
    threshold=[f for f in all_forces if f['global_steps'] in [191999,192000,192001]]
    applied=[f for f in all_forces if f['nonzero_body_vectors']>0]
    if suite['state']=='completed':
        assert suite['retained_live_completed_updates']==10000
        assert applied and any(f['global_steps']>192000 for f in applied)
        assert {f['global_steps'] for f in threshold}=={191999,192000,192001}
        assert all(f['nonzero_body_vectors']==0 for f in threshold if f['global_steps']<=192000)
    summary={'suite':str(args.suite),'state':suite['state'],
        'target_completed_updates':10000,'actual_completed_updates':suite.get('retained_live_completed_updates',0),
        'cumulative_executed_updates':suite.get('cumulative_executed_updates',0),
        'cumulative_executed_samples':suite.get('cumulative_executed_samples',0),
        'cumulative_gpu_child_seconds':suite['cumulative_gpu_child_seconds'],
        'wall_samples_per_second':suite.get('cumulative_executed_samples',0)/max(1,suite['cumulative_gpu_child_seconds']),
        'attempt_resources':attempt_resources,'initial_states':initial_states,
        'retained_rollout_samples':suite.get('retained_live_completed_updates',0)*4096*24,
        'logged_repeated_updates':sum(a.get('rollback_updates',0) for a in suite['attempts']),
        'max_gpu_used_mib':max((r['memory_mib'] for r in all_resources),default=0),
        'peak_torch_allocated_bytes':max((m['torch_peak_allocated_bytes'] for m in all_metrics),default=0),
        'all_recorded_updates_finite':all(all(m['finite'].values()) for m in all_metrics),
        'all_saved_checkpoints_finite':all(all(c['finite'].values()) for c in all_checkpoints),
        'checkpoint_count':len(all_checkpoints),'force_samples':len(all_forces),
        'nonzero_force_samples':len(applied),'threshold_evidence':threshold,
        'first_recorded_nonzero':applied[0] if applied else None,'tracking':cloud,
        'scope':'Training only; force evidence is nonzero GLOBAL_SPACE tensor submission and normal simulate call, not an independent force sensor or task-performance evaluation'}
    phase_stats={}
    import statistics
    for phase,lo,hi in [('pre_force_last500',7501,8000),('force_first500',8001,8500),('force_last500',9501,10000)]:
        phase_stats[phase]={'completed_update_range':[lo,hi]}
        for tag in ['Train/mean_reward','Loss/value_function','Loss/surrogate','Loss/mean_adaptation_module_loss']:
            values=[e['value'] for e in scalar_rows if e['tag']==tag and lo<=e['step']+1<=hi]
            if values:phase_stats[phase][tag]={'count':len(values),'mean':statistics.mean(values),'min':min(values),'max':max(values)}
        for label in ['force_ee_loss','force_base_loss']:
            values=[m['adaptation_components'][label] for m in all_metrics if lo<=m['completed_updates']<=hi]
            if values:phase_stats[phase][label]={'count':len(values),'mean':statistics.mean(values),'min':min(values),'max':max(values)}
    summary['training_phase_statistics']=phase_stats
    summary['max_sampled_applied_force_norm_N']=max((f['max_force_norm'] for f in all_forces),default=0)
    dump(args.output/'audit.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,2,figsize=(13,11),layout='constrained')
    plots=[('Train/mean_reward','Mean training reward'),('Loss/value_function','Value loss'),
           ('Loss/surrogate','Surrogate loss'),('Loss/mean_adaptation_module_loss','Estimator loss'),
           ('Loss/learning_rate','Learning rate'),('Perf/total_fps','Rollout samples per second')]
    for ax,(tag,title) in zip(axs.flat,plots):
        for attempt in suite['attempts']:
            rows=[e for e in scalar_rows if e['tag']==tag and e['run']==Path(attempt['run']).name]
            if rows:ax.plot([e['step']+1 for e in rows],[e['value'] for e in rows],linewidth=.7,label=Path(attempt['run']).name[-2:])
        ax.axvline(8000,color='darkred',linestyle='--',linewidth=1)
        for attempt in suite['attempts'][1:]:
            ax.axvline(attempt['start_completed_updates'],color='gray',linestyle=':',linewidth=.8)
        ax.set(title=title,xlabel='Completed PPO updates');ax.grid(alpha=.2)
        if len(suite['attempts'])>1:ax.legend(fontsize=8)
    fig.suptitle('UniFP B2+Z1 baseline | 4096 envs | seed 1 | dashed: force gate | dotted: resume')
    fig.savefig(args.output/'training-curves.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for attempt in suite['attempts']:
        name=Path(attempt['run']).name
        start=attempt['start_completed_updates']
        own=[m for m in all_metrics if m['completed_updates']>start and
             m['attempt_completed_updates']==m['completed_updates']-start]
        # Rows are identified by their attempt-relative counters, including rollback work.
        if own:axs[0,0].semilogy([m['completed_updates'] for m in own],
            [max(1e-15,m['adaptation_components']['force_ee_loss']) for m in own],linewidth=.7,label=name[-2:])
        reward=[r for r in scalar_rows if r['run']==name and r['tag']=='Episode/rew_tracking_ee_force_world']
        if reward:axs[0,1].plot([r['step']+1 for r in reward],[r['value'] for r in reward],linewidth=.7,label=name[-2:])
    coords=[math.ceil(f['global_steps']/24) for f in all_forces]
    axs[1,0].plot(coords,[f['max_force_norm'] for f in all_forces],'.-',linewidth=.7,markersize=3)
    axs[1,1].plot(coords,[f['nonzero_gripper_vectors'] for f in all_forces],'.-',linewidth=.7,markersize=3)
    for ax,title in zip(axs.flat,['Force estimator training loss (upstream normalization)',
          'Training reward: gripper force tracking','Sampled external force maximum (N)',
          'Sampled environments with nonzero gripper force']):
        ax.set(title=title,xlabel='PPO update',xlim=(7500,10000));ax.axvline(8000,color='darkred',linestyle='--',linewidth=1);ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=8);axs[0,1].legend(fontsize=8)
    fig.suptitle('Force-phase training diagnostics | raw submitted forces in GLOBAL_SPACE')
    fig.savefig(args.output/'force-phase-curves.png',dpi=160);plt.close(fig)
    assert not torch.cuda.is_initialized()
    print(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
