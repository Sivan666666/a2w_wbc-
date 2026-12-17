#!/usr/bin/env python3
"""CPU-only checks for the frozen input and actual continuation state/checkpoints."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent;ID='unifp-cont20k-20261115'
sys.path.insert(0,str(CODE))
from bootstrap.run_continuation20k import INITIAL,INITIAL_SHA

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','training'],required=True);args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import torch
    torch.set_num_threads(2)
    from bootstrap.baseline_audit import finite_tree
    from bootstrap.verify_resume import compare
    root=ROOT/'runs'/ID;root.mkdir(exist_ok=True)
    initial=torch.load(INITIAL,map_location='cpu')
    assert sha(INITIAL)==INITIAL_SHA and initial['checkpoint_version']==2 and initial['history_complete'] is True
    assert initial['iter']==10000 and initial['training_state']['global_steps']==240001
    assert initial['training_state']['tot_timesteps']==983040000 and finite_tree(initial)
    reference=ROOT/'deliveries/unifp-fixed-eval-20261115'
    assert sha(reference/'MANIFEST.sha256')=='be5ed710812d7e9b2e04d23022f1e4f6bf83bad8a6ed367e6f2f145b69e7c10f'
    manifest={line.split(None,1)[1]:line.split(None,1)[0] for line in (reference/'MANIFEST.sha256').read_text().splitlines()}
    for name in ['reports/per-group-results.json','reports/aggregate.json','reports/PROTOCOL.md']:
        assert sha(reference/name)==manifest[name]
    report={'status':'PASS','mode':'CPU-only','stage':args.stage,'input_checkpoint':str(INITIAL),
        'input_sha256':INITIAL_SHA,'input_completed_updates':10000,'input_global_steps':240001,
        'full_input_state_finite':True,'model_tensors':len(initial['model_state_dict']),
        'main_adam_entries':len(initial['optimizer_state_dict']['state']),
        'estimator_adam_entries':len(initial['estimator_optimizer_state_dict']['state']),
        'historical_evaluation_package':str(reference),'historical_manifest_sha256':sha(reference/'MANIFEST.sha256'),
        'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()}
    if args.stage=='prepare':
        assert len(json.loads((reference/'reports/per-group-results.json').read_text()))==12
        dump(root/'preparation.json',report)
    else:
        suite=json.loads((root/'suite.json').read_text());assert suite['training_completed']
        checks=[];checkpoints=[]
        for attempt in suite['train_attempts']:
            run=Path(attempt['run'])
            if not run.exists():continue
            if (run/'training-state-before.pt').exists():
                before=torch.load(run/'training-state-before.pt',map_location='cpu')
                source=torch.load(attempt['checkpoint'],map_location='cpu')
                equal={}
                for key in before:
                    compare(source[key],before[key]);equal[key]='exact_equal'
                checks.append({'run':str(run),'checkpoint':attempt['checkpoint'],
                    'checkpoint_sha256':sha(Path(attempt['checkpoint'])),'loaded_snapshot_sha256':sha(run/'training-state-before.pt'),
                    'comparison':equal,'rtol':0,'atol':0})
                config=json.loads((run/'effective-config.json').read_text())
                baseline=ROOT/'deliveries/unifp-baseline10k-20261114/raw/runs/unifp-baseline10k-20261114-train-a2/effective-config.json'
                old=json.loads(baseline.read_text())
                compare(config['env'],old['env'])
                compare(config['train']['algorithm'],old['train']['algorithm'])
                compare(config['train']['policy'],old['train']['policy'])
            for cp in sorted((run/'train').glob('*/model_*.pt')):
                entry={'file':str(cp),'sha256':sha(cp),'bytes':cp.stat().st_size}
                try:obj=torch.load(cp,map_location='cpu')
                except Exception as exc:
                    entry.update(loadable=False,exception_type=type(exc).__name__);checkpoints.append(entry);continue
                assert obj['checkpoint_version']==2 and obj['history_complete'] is True
                assert int(cp.stem.split('_')[-1])==obj['iter']
                assert obj['training_state']['global_steps']==1+24*obj['iter']
                assert obj['training_state']['tot_timesteps']==4096*24*obj['iter']
                assert finite_tree(obj)
                entry.update(loadable=True,completed_updates=obj['iter'],global_steps=obj['training_state']['global_steps'],full_state_finite=True)
                checkpoints.append(entry)
        final=Path(suite['final_model_20000']['file']);obj=torch.load(final,map_location='cpu')
        assert obj['iter']==20000 and obj['training_state']['global_steps']==480001 and finite_tree(obj)
        final_run=next(Path(a['run']) for a in suite['train_attempts'] if final.is_relative_to(Path(a['run']))) if hasattr(final,'is_relative_to') else next(Path(a['run']) for a in suite['train_attempts'] if Path(a['run']) in final.parents)
        after=torch.load(final_run/'training-state-after.pt',map_location='cpu')
        compare({key:obj[key] for key in after},after)
        for attempt in suite['train_attempts']:
            metrics=Path(attempt['run'])/'training-metrics.jsonl'
            if metrics.exists():assert all(all(json.loads(line)['finite'].values()) for line in metrics.read_text().splitlines())
        report.update(actual_completed_updates=20000,additional_retained_updates=10000,final_model=str(final),
            final_sha256=sha(final),final_global_steps=480001,all_logged_updates_finite=True,
            final_snapshot_exact=True,loaded_state_checks=checks,checkpoints=checkpoints,
            logged_updates_current_round=suite['logged_train_updates'],cumulative_train_gpu_seconds=suite['cumulative_train_gpu_seconds'])
        dump(root/'training-verified.json',report)
    assert not torch.cuda.is_initialized()
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
