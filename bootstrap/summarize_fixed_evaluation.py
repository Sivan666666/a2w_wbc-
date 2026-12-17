#!/usr/bin/env python3
"""CPU recomputation of all fixed-policy groups and seed-level paired comparisons."""
import argparse,csv,hashlib,json,os,statistics,sys
from pathlib import Path
import numpy as np
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
from bootstrap.eval_metrics import summarize,load_chunks,validate_raw

def dump(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def equal(a,b,path='root'):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:equal(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,path+'.'+str(i))
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        assert np.isclose(a,b,rtol=1e-10,atol=1e-10),(path,a,b)
    else:assert a==b,(path,a,b)

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    suite=json.loads((args.suite/'suite.json').read_text());assert suite['state']=='completed' and len(suite['groups'])==12
    args.output.mkdir(exist_ok=False)
    reports={};allrows=[];exposure=[];init=[];checks=[];metadata={}
    for key,group in suite['groups'].items():
        run=Path(group['run']);saved=json.loads((run/'metrics.json').read_text())
        data=load_chunks(run/'timeseries')
        assert np.array_equal(data['step'],np.arange(3000))
        assert data['done'].shape==(3000,64)
        assert all(np.isfinite(value).all() for value in data.values())
        again=summarize(data,250);validation=validate_raw(data)
        for part in ['metrics','resets','exposure']:equal(again[part],saved[part],key+'.'+part)
        assert saved['control_steps']==3000 and abs(saved['simulation_seconds']-60)<1e-3
        fixed=json.loads((run/'model-unchanged.json').read_text())
        assert fixed['all_exact_equal'] and fixed['optimizer_steps']==0
        assert fixed['initial_tensor_sha256']==fixed['final_tensor_sha256']
        cfg=json.loads((run/'effective-config.json').read_text());contract=json.loads((run/'metric-contract.json').read_text())
        assert cfg['env']['domain_rand']['push_robots'] is False and cfg['env']['commands']['zero_vel_cmd_prob']==.3
        assert cfg['env']['env']['num_envs']==64 and cfg['train']['seed']==group['seed']
        assert sha(Path(cfg['checkpoint']))==cfg['checkpoint_sha256']==saved['checkpoint_sha256']
        if group['condition']=='noforce':assert again['exposure']['external_nonzero']==0 and again['exposure']['command_nonzero']==0
        else:assert again['exposure']['external_nonzero']>0 and again['exposure']['command_nonzero']>0
        reports[key]=saved;metadata[key]={'config':cfg,'contract':contract,'run':str(run)}
        for metric,buckets in again['metrics'].items():
            for bucket,values in buckets.items():
                allrows.append({'group':key,'model':group['model'],'condition':group['condition'],'seed':group['seed'],
                    'metric':metric,'bucket':bucket,'n':values['n'],'mean_l2':values['mean_l2'],
                    'vector_rmse':values['vector_rmse'],'axis_rmse':json.dumps(values['axis_rmse']),
                    'axis_bias':json.dumps(values['axis_bias'])})
        exposure.append({'group':key,'model':group['model'],'condition':group['condition'],'seed':group['seed'],
            **again['exposure'],**{k:again['resets'][k] for k in ['resets_main','resets_warmup','contact','roll','pitch','timeout']}})
        checks.append({'group':key,'raw_chunks':len(list((run/'timeseries').glob('chunk-*.npz'))),
            'raw_samples':192000,'primary_samples':again['exposure']['samples_main'],
            'raw_recomputed_metrics_equal':True,'model_unchanged':True,'raw_validation':validation,
            'metric_file_sha256':sha(run/'metrics.json')})
        del data
    # Initialization arrays and full effective config are paired, not just names/seeds.
    for condition in ['noforce','force']:
        for seed in [1,2,3]:
            k0='m8000-%s-s%s'%(condition,seed);k1='m10000-%s-s%s'%(condition,seed)
            a=metadata[k0];b=metadata[k1]
            equal(a['config']['env'],b['config']['env'])
            comparisons={}
            with np.load(Path(a['run'])/'initial-environment.npz') as x,np.load(Path(b['run'])/'initial-environment.npz') as y:
                assert x.files==y.files
                for field in x.files:
                    assert x[field].shape==y[field].shape
                    comparisons[field]={'exact':bool(np.array_equal(x[field],y[field])),
                        'max_abs_diff':float(np.max(np.abs(x[field].astype(np.float64)-y[field].astype(np.float64))))}
            init.append({'condition':condition,'seed':seed,'environment_configs_exact':True,'arrays':comparisons})
    metrics=list(next(iter(reports.values()))['metrics'])
    paired=[];aggregates=[]
    for condition in ['noforce','force']:
        for metric in metrics:
            for bucket in ['all','zero_external','nonzero_external']:
                values={model:[reports['m%s-%s-s%s'%(model,condition,seed)]['metrics'][metric][bucket]['vector_rmse'] for seed in [1,2,3]]
                        for model in [8000,10000]}
                if any(v is None for x in values.values() for v in x):
                    aggregates.append({'condition':condition,'metric':metric,'bucket':bucket,'seeds':0,
                        'mean_8000':None,'sd_8000':None,'mean_10000':None,'sd_10000':None,'paired_delta_mean':None,'paired_delta_sd':None})
                    continue
                diffs=[b-a for a,b in zip(values[8000],values[10000])]
                for seed,a,b,d in zip([1,2,3],values[8000],values[10000],diffs):
                    paired.append({'condition':condition,'metric':metric,'bucket':bucket,'seed':seed,
                                   'model8000':a,'model10000':b,'delta_10000_minus_8000':d})
                aggregates.append({'condition':condition,'metric':metric,'bucket':bucket,'seeds':3,
                    'mean_8000':statistics.mean(values[8000]),'sd_8000':statistics.stdev(values[8000]),
                    'mean_10000':statistics.mean(values[10000]),'sd_10000':statistics.stdev(values[10000]),
                    'paired_delta_mean':statistics.mean(diffs),'paired_delta_sd':statistics.stdev(diffs)})
    def table(name,rows):
        with (args.output/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    table('per-seed-metrics.csv',allrows);table('exposure-resets.csv',exposure)
    table('paired-differences.csv',paired);table('aggregate.csv',aggregates)
    dump(args.output/'per-group-results.json',reports);dump(args.output/'initialization-pairs.json',init)
    dump(args.output/'raw-recomputation.json',checks);dump(args.output/'aggregate.json',aggregates)
    tracking=[{'group':key,**json.loads((Path(group['run'])/'swanlab.json').read_text())} for key,group in suite['groups'].items()]
    audit={'status':'completed','groups':12,'successful_samples_raw':12*192000,'successful_samples_main':12*176000,
        'attempts':len(suite['attempts']),'cumulative_gpu_child_seconds':suite['cumulative_gpu_child_seconds'],
        'all_raw_finite':True,'all_metrics_recomputed':True,'all_models_unchanged':True,
        'initial_pairs_exact':all(all(field['exact'] for field in pair['arrays'].values()) for pair in init),
        'initialization_pair_details':'initialization-pairs.json','tracking':tracking,
        'statistics':'seed-equal mean and sample SD; paired 10000-minus-8000 differences; no time/env independence assumption',
        'models':{str(model):next(r['checkpoint_sha256'] for r in reports.values() if r['model']==model) for model in [8000,10000]},
        'limits':['Additional 2000 training updates and force curriculum are confounded; comparison is descriptive.',
                  'Policy-dependent resets can diverge subsequent stochastic commands/forces; exposure is reported.',
                  'Force labels are injected external forces in yaw frame, not measured contact reaction forces.',
                  'Three seeds provide a limited replication set; no significance or success threshold imposed.']}
    dump(args.output/'audit.json',audit)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    panels=[('base_xy_m_s','all','Base XY velocity RMSE (m/s)'),('base_yaw_rad_s','all','Base yaw velocity RMSE (rad/s)'),
            ('ee_raw_m','all','EE original-target RMSE (m)'),('ee_offset_m','all','EE force-offset-target RMSE (m)'),
            ('gripper_force_est_N','zero_external','Force estimate RMSE: zero external (N)'),
            ('gripper_force_est_N','nonzero_external','Force estimate RMSE: nonzero external (N)')]
    for ax,(metric,bucket,title) in zip(axes.flat,panels):
        for ci,condition in enumerate(['noforce','force']):
            row=next(a for a in aggregates if a['condition']==condition and a['metric']==metric and a['bucket']==bucket)
            if row['seeds']==0:
                ax.text(ci,.02,'n=0',ha='center',transform=ax.get_xaxis_transform());continue
            for mi,model in enumerate([8000,10000]):
                pos=ci+(mi-.5)*.25;color=['#2563eb','#ea580c'][mi]
                ax.errorbar(pos,row['mean_'+str(model)],yerr=row['sd_'+str(model)],fmt='o',capsize=4,color=color,label=str(model) if ci==0 else None)
                points=[reports['m%s-%s-s%s'%(model,condition,s)]['metrics'][metric][bucket]['vector_rmse'] for s in [1,2,3]]
                ax.scatter(np.array([pos-.035,pos,pos+.035]),points,color=color,alpha=.6,s=15)
        ax.set(title=title,xticks=[0,1],xticklabels=['No external force','Force recipe'],xlim=(-.5,1.5));ax.grid(axis='y',alpha=.2)
        ax.set_ylim(bottom=0)
    axes[0,0].legend(title='Checkpoint')
    fig.suptitle('UniFP fixed policy | 64 envs × 60 s | first 5 s excluded | dots: seeds; bars: seed SD')
    fig.savefig(args.output/'comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
