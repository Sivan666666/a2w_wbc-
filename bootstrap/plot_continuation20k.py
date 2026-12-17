#!/usr/bin/env python3
"""CPU export of current-round raw training scalars; all attempts remain visible."""
import argparse,csv,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
s=json.loads((ROOT/'runs/unifp-cont20k-20261115/suite.json').read_text());assert s['training_completed']
rows=[]
for attempt in s['train_attempts']:
    run=Path(attempt['run'])
    if not (run/'train').exists():continue
    for folder in (run/'train').glob('*'):
        if not folder.is_dir():continue
        events=EventAccumulator(str(folder),size_guidance={'scalars':0});events.Reload()
        for tag in events.Tags()['scalars']:
            for e in events.Scalars(tag):rows.append({'run':run.name,'tag':tag,'step':e.step,'value':e.value,'wall_time':e.wall_time})
args.output.mkdir(parents=True,exist_ok=True)
with (args.output/'training-scalars.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,2,figsize=(13,11),layout='constrained')
for ax,(tag,title) in zip(axes.flat,[('Train/mean_reward','Mean training reward'),('Loss/value_function','Value loss'),
 ('Loss/surrogate','Surrogate loss'),('Loss/mean_adaptation_module_loss','Estimator loss'),
 ('Loss/learning_rate','Learning rate'),('Perf/total_fps','Rollout samples per second')]):
    for attempt in s['train_attempts']:
        run=Path(attempt['run']).name;r=[x for x in rows if x['run']==run and x['tag']==tag]
        if r:ax.plot([x['step']+1 for x in r],[x['value'] for x in r],linewidth=.7,label=run.rsplit('-',1)[-1])
    ax.set(title=title,xlabel='Completed PPO updates',xlim=(10000,20000));ax.grid(alpha=.2)
    if len(s['train_attempts'])>1:ax.legend(fontsize=8)
fig.suptitle('UniFP continuation | original training recipe | 4096 envs | seed 1 | 10000 to 20000')
fig.savefig(args.output/'continuation-training-curves.png',dpi=160);plt.close(fig)
print('Exported',len(rows),'training scalars')
