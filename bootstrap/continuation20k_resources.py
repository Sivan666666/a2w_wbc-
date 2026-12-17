#!/usr/bin/env python3
"""Read-only resource preselection; actual launch still performs three checks and UUID flock."""
import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
gpus=[]
for line in rows.splitlines():
    uuid,memory,util=[x.strip() for x in line.split(',')]
    gpus.append({'uuid':uuid,'memory_mib':int(memory),'utilization':int(util)})
candidates=sorted([r for r in gpus if r['memory_mib']<1024 and r['utilization']<10],key=lambda r:(r['memory_mib'],r['utilization']))
record={'time':time.time(),'gpus':gpus,'candidate_uuid':candidates[0]['uuid'] if candidates else None,
        'note':'Preselection only; launcher rechecks resident PID stability and acquires the shared lock'}
folder=ROOT/'runs/unifp-cont20k-20261115';folder.mkdir(exist_ok=True)
with (folder/'resource-wait.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
print(json.dumps(record))
