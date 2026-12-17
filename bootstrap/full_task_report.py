"""Aggregate exact completed-update rows and seven specified evaluation artifacts."""
import sys,json,csv,hashlib,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import torch
    spec=json.loads(Path(sys.argv[1]).read_text());out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
    rows={};attempts=[];failed_rollouts=0
    for name in spec['training_attempts']:
        p=Path(name);status=json.loads((p/'status.json').read_text()) if (p/'status.json').exists() else None
        raw=[json.loads(x) for x in (p/'training.jsonl').read_text().splitlines()] if (p/'training.jsonl').exists() else []
        commits=[json.loads(x) for x in (p/'checkpoints.jsonl').read_text().splitlines()] if (p/'checkpoints.jsonl').exists() else []
        assert status is not None, 'Report only stopped/completed attempts'
        boundary=None
        for checkpoint in [p/'models/last_complete.pt',p/'models/model_0.pt']:
            if checkpoint.exists():
                cp=torch.load(checkpoint,map_location='cpu')
                boundary={'file':str(checkpoint),'iteration':int(cp['iter']),'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
                break
        committed={c['iteration'] for c in commits if c['kind']=='rolling'}
        if boundary:
            # A complete atomic checkpoint also covers an interruption before its log append.
            committed.update(r['update'] for r in raw if r['update']<=boundary['iteration'])
        for r in raw:
            # The matching committed checkpoint record is required, not just a progress row.
            if r['update'] in committed:
                assert r['update'] not in rows,'Duplicate completed update: inspect recovery lineage'
                rows[r['update']]=r
        coverage=[json.loads(x) for x in (p/'force-coverage.jsonl').read_text().splitlines()] if (p/'force-coverage.jsonl').exists() else []
        extra=sum(c['update'] not in committed for c in coverage)*4096;failed_rollouts+=extra
        attempts.append({'run':name,'status':status,'published_rows':len(raw),'committed_rows':sum(r['update'] in committed for r in raw),'checkpoint_boundary':boundary,'abandoned_sample_rows':extra})
    ordered=[rows[k] for k in sorted(rows)]
    assert list(sorted(rows))==list(range(1,len(rows)+1))
    groups=[]
    for path in spec.get('analyses',[]):
        data=json.loads((Path(path)/'summary.json').read_text());groups.append({'path':path,**data})
    x=np.array([r['update'] for r in ordered]);fig,axes=plt.subplots(2,2,figsize=(12,7))
    if len(x):
        def smooth(y,w=100):return np.convolve(y,np.ones(min(w,len(y)))/min(w,len(y)),mode='valid')
        for ax,key,label in zip(axes.flat,['mean_reward','failed','std_mean','nonzero_force_rows'],['Reward per control step','Non-timeout episode ends per update','Policy std (mean)','Nonzero external-force rows per update']):
            y=np.array([r[key] for r in ordered]);z=smooth(y);ax.plot(x,y,color='steelblue',alpha=.25,linewidth=.5);ax.plot(x[-len(z):],z,color='navy',linewidth=1.);ax.axvline(8000,color='gray',linestyle='--');ax.set(xlabel='Completed updates',ylabel=label);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'training.png',dpi=150);plt.close(fig)
    result={'completed_updates':len(rows),'logical_samples':len(rows)*4096*24,'failed_extra_sample_rows':failed_rollouts,'attempts':attempts,'evaluation_groups':len(groups),'nonzero_force_training_rows':sum(r['nonzero_force_rows'] for r in ordered),'first_nonzero_force_update':next((r['update'] for r in ordered if r['nonzero_force_rows']),None),'task_adoption':'Pending measured full-task and contact evidence; no automatic adoption based on completion flag.'}
    (out/'training-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if ordered:
        with (out/'training.csv').open('w') as f:
            keys=['update','global_steps','samples','mean_reward','failed','ended','short_episodes','moving_command_rows','nonzero_force_rows','nonzero_force_command_rows','learning_rate','std_mean','seconds'];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in ordered)
    (out/'evaluation-summary.json').write_text(json.dumps(groups,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
