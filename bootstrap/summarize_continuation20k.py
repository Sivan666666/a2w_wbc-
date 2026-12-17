#!/usr/bin/env python3
"""Recompute only the six new raw evaluations; reuse frozen historical results for 3-model comparison."""
import argparse,csv,hashlib,json,math,os,statistics,sys
from pathlib import Path
import numpy as np
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent;ID='unifp-cont20k-20261115'
sys.path.insert(0,str(CODE))
from bootstrap.eval_metrics import summarize,load_chunks,validate_raw
from bootstrap.summarize_fixed_evaluation import equal

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    root=ROOT/'runs'/ID;s=json.loads((root/'suite.json').read_text());assert s['state']=='completed' and len(s['eval_groups'])==6
    training=json.loads((root/'training-verified.json').read_text());assert training['status']=='PASS'
    oldroot=ROOT/'deliveries/unifp-fixed-eval-20261115'
    assert sha(oldroot/'MANIFEST.sha256')=='be5ed710812d7e9b2e04d23022f1e4f6bf83bad8a6ed367e6f2f145b69e7c10f'
    oldmanifest={line.split(None,1)[1]:line.split(None,1)[0] for line in (oldroot/'MANIFEST.sha256').read_text().splitlines()}
    source=oldroot/'reports/per-group-results.json';assert sha(source)==oldmanifest['reports/per-group-results.json']
    reports=json.loads(source.read_text());assert len(reports)==12
    groups={key:{**group,'run':str(oldroot/'raw/runs'/Path(group['run']).name),'origin':'historical_frozen'}
            for key,group in json.loads((oldroot/'INDEX.json').read_text())['groups'].items()}
    checks=[]
    for key,g in s['eval_groups'].items():
        run=Path(g['run']);saved=json.loads((run/'metrics.json').read_text());data=load_chunks(run/'timeseries')
        assert np.array_equal(data['step'],np.arange(3000)) and data['done'].shape==(3000,64)
        assert all(np.isfinite(x).all() for x in data.values())
        again=summarize(data,250);v=validate_raw(data)
        for k in ['metrics','resets','exposure']:equal(again[k],saved[k],key+'.'+k)
        fixed=json.loads((run/'model-unchanged.json').read_text())
        assert fixed['all_exact_equal'] and fixed['initial_tensor_sha256']==fixed['final_tensor_sha256'] and fixed['optimizer_steps']==0
        assert saved['model']==20000 and abs(saved['simulation_seconds']-60)<1e-3 and again['exposure']['samples_main']==176000
        assert saved['checkpoint_sha256']==s['final_model_20000']['sha256']
        reports[key]=saved;groups[key]={**g,'origin':'new_current_round'}
        checks.append({'group':key,'status':'PASS','raw_recomputed_equal':True,'model_unchanged':True,'raw_validation':v,
                       'raw_samples':192000,'main_samples':176000,'metrics_sha256':sha(run/'metrics.json')})
        del data
    assert len(reports)==18
    args.output.mkdir(exist_ok=False)
    dump(args.output/'per-group-results.json',reports);dump(args.output/'new-raw-recomputation.json',checks)
    dump(args.output/'training-verification.json',training)
    pairs=[]
    for condition in ['noforce','force']:
        for seed in [1,2,3]:
            new=Path(groups['m20000-%s-s%s'%(condition,seed)]['run'])
            newcfg=json.loads((new/'effective-config.json').read_text())
            for model in [8000,10000]:
                old=Path(groups['m%s-%s-s%s'%(model,condition,seed)]['run'])
                cfg=json.loads((old/'effective-config.json').read_text());equal(cfg['env'],newcfg['env'])
                diffs={}
                with np.load(old/'initial-environment.npz') as a,np.load(new/'initial-environment.npz') as b:
                    assert a.files==b.files
                    for name in a.files:
                        diffs[name]={'exact':bool(np.array_equal(a[name],b[name])),
                            'max_abs_diff':float(np.abs(a[name].astype(float)-b[name].astype(float)).max())}
                pairs.append({'condition':condition,'seed':seed,'models':[model,20000],
                              'env_config_exact':True,'initial_arrays':diffs})
    dump(args.output/'new-initialization-pairs.json',pairs)
    longrows=[];wide=[];exposure=[]
    for key,x in reports.items():
        m=x['metrics'];z=x['resets'];e=x['exposure']
        for metric,buckets in m.items():
            for bucket,a in buckets.items():
                longrows.append({'group':key,'model':x['model'],'condition':x['condition'],'seed':x['seed'],
                    'metric':metric,'bucket':bucket,'n':a['n'],'mean_l2':a['mean_l2'],'vector_rmse':a['vector_rmse'],
                    'axis_rmse':json.dumps(a['axis_rmse']),'axis_bias':json.dumps(a['axis_bias'])})
        wide.append({'group':key,'model':x['model'],'condition':x['condition'],'seed':x['seed'],
            'base_xy_rmse_m_s':m['base_xy_m_s']['all']['vector_rmse'],'yaw_rmse_rad_s':m['base_yaw_rad_s']['all']['vector_rmse'],
            'ee_raw_rmse_m':m['ee_raw_m']['all']['vector_rmse'],'ee_offset_rmse_m':m['ee_offset_m']['all']['vector_rmse'],
            'force_zero_rmse_N':m['gripper_force_est_N']['zero_external']['vector_rmse'],
            'force_nonzero_rmse_N':m['gripper_force_est_N']['nonzero_external']['vector_rmse'],
            'resets_main':z['resets_main'],'timeout':z['timeout'],'roll':z['roll'],'pitch':z['pitch'],'contact':z['contact'],
            'non_timeout_resets':z['resets_main']-z['timeout']})
        exposure.append({'group':key,'model':x['model'],'condition':x['condition'],'seed':x['seed'],**e})
    aggregates=[];paired=[]
    for condition in ['noforce','force']:
        for metric in next(iter(reports.values()))['metrics']:
            for bucket in ['all','zero_external','nonzero_external']:
                row={'condition':condition,'metric':metric,'bucket':bucket}
                values={}
                for model in [8000,10000,20000]:
                    v=[reports['m%s-%s-s%s'%(model,condition,seed)]['metrics'][metric][bucket]['vector_rmse'] for seed in [1,2,3]]
                    values[model]=v;valid=all(x is not None for x in v)
                    row['mean_'+str(model)]=statistics.mean(v) if valid else None
                    row['sd_'+str(model)]=statistics.stdev(v) if valid else None
                for a,b in [(8000,10000),(10000,20000),(8000,20000)]:
                    valid=all(x is not None for x in values[a]+values[b]);diffs=[y-x for x,y in zip(values[a],values[b])] if valid else []
                    row['delta_%s_minus_%s_mean'%(b,a)]=statistics.mean(diffs) if valid else None
                    row['delta_%s_minus_%s_sd'%(b,a)]=statistics.stdev(diffs) if valid else None
                    for seed,d in zip([1,2,3],diffs):paired.append({'condition':condition,'metric':metric,'bucket':bucket,
                        'seed':seed,'from_model':a,'to_model':b,'delta':d})
                aggregates.append(row)
    for condition in ['noforce','force']:
        extra={}
        for name in ['non_timeout_resets','external_nonzero_fraction','external_rms_N','command_rms_N']:
            values={}
            for model in [8000,10000,20000]:
                v=[]
                for seed in [1,2,3]:
                    x=reports['m%s-%s-s%s'%(model,condition,seed)]
                    if name=='non_timeout_resets':value=x['resets']['resets_main']-x['resets']['timeout']
                    elif name=='external_nonzero_fraction':value=x['exposure']['external_nonzero']/x['exposure']['samples_main']
                    elif name=='external_rms_N':value=x['exposure']['external_vector_rms_N']
                    else:value=x['exposure']['command_vector_rms_N']
                    v.append(value)
                values[model]=v
            row={'condition':condition,'metric':name,'bucket':'all'}
            for model,v in values.items():
                row['mean_'+str(model)]=statistics.mean(v);row['sd_'+str(model)]=statistics.stdev(v)
            for a,b in [(8000,10000),(10000,20000),(8000,20000)]:
                ds=[y-x for x,y in zip(values[a],values[b])]
                row['delta_%s_minus_%s_mean'%(b,a)]=statistics.mean(ds)
                row['delta_%s_minus_%s_sd'%(b,a)]=statistics.stdev(ds)
            aggregates.append(row)
    table(args.output/'per-seed-metrics.csv',longrows);table(args.output/'per-seed-primary.csv',wide)
    table(args.output/'exposure.csv',exposure);table(args.output/'aggregate.csv',aggregates);table(args.output/'paired-differences.csv',paired)
    dump(args.output/'aggregate.json',aggregates)
    audit={'status':'completed','new_training_retained_updates':10000,'model_completed_updates':20000,
        'new_eval_groups':6,'historical_eval_groups_reused':12,'comparison_groups':18,
        'new_raw_samples':1152000,'new_primary_samples':1056000,'comparison_primary_samples':3168000,
        'training_gpu_seconds':s['cumulative_train_gpu_seconds'],'evaluation_gpu_seconds':s['cumulative_eval_gpu_seconds'],
        'logged_training_updates':s['logged_train_updates'],'train_attempts':len(s['train_attempts']),'eval_attempts':len(s['eval_attempts']),
        'input_model_10000_sha256':s['initial_sha256'],'final_model_20000':s['final_model_20000'],
        'old_results_sha256':sha(source),'historical_manifest_sha256':sha(oldroot/'MANIFEST.sha256'),
        'all_new_raw_recomputed':True,'all_new_models_unchanged':True,'new_initial_pairs_all_exact':all(all(x['exact'] for x in p['initial_arrays'].values()) for p in pairs),
        'scope':'Only 20000 was newly evaluated; historical 8000/10000 frozen results reused, not rerun',
        'limitations':['Same nominal config and seed, not identical physical initialization or later force trajectories.',
                       'Training duration and force curriculum are confounded; descriptive comparisons, three seeds only.']}
    dump(args.output/'audit.json',audit)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    panels=[('base_xy_m_s','all','Base XY velocity RMSE (m/s)'),('base_yaw_rad_s','all','Base yaw velocity RMSE (rad/s)'),
      ('ee_raw_m','all','EE original-target RMSE (m)'),('ee_offset_m','all','EE force-offset-target RMSE (m)'),
      ('gripper_force_est_N','zero_external','Force estimate: zero external (N)'),('gripper_force_est_N','nonzero_external','Force estimate: nonzero external (N)')]
    for ax,(metric,bucket,title) in zip(axes.flat,panels):
        for ci,condition in enumerate(['noforce','force']):
            row=next(r for r in aggregates if r['condition']==condition and r['metric']==metric and r['bucket']==bucket)
            for mi,model in enumerate([8000,10000,20000]):
                if row['mean_'+str(model)] is None:
                    if mi==0:ax.text(ci,.02,'n=0',ha='center',transform=ax.get_xaxis_transform())
                    continue
                pos=ci+(mi-1)*.22;color=['#2563eb','#ea580c','#16a34a'][mi]
                ax.errorbar(pos,row['mean_'+str(model)],yerr=row['sd_'+str(model)],fmt='o',capsize=3,color=color,label=str(model) if ci==0 else None)
                v=[reports['m%s-%s-s%s'%(model,condition,seed)]['metrics'][metric][bucket]['vector_rmse'] for seed in [1,2,3]]
                ax.scatter([pos-.025,pos,pos+.025],v,color=color,s=12,alpha=.6)
        ax.set(title=title,xticks=[0,1],xticklabels=['No external force','Force recipe'],xlim=(-.5,1.5),ylim=(0,None));ax.grid(axis='y',alpha=.2)
    axes[0,0].legend(title='Checkpoint')
    fig.suptitle('UniFP 8000 / 10000 / 20000 | same evaluation protocol | seed mean and sample SD')
    fig.savefig(args.output/'three-model-comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
