#!/usr/bin/env python3
"""Wide convenience table from already-verified per-group metrics; no simulation."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--reports',type=Path,required=True);args=p.parse_args()
groups=json.loads((args.reports/'per-group-results.json').read_text())
rows=[]
for key,x in groups.items():
    z=x['resets'];m=x['metrics']
    rows.append({'group':key,'model':x['model'],'condition':x['condition'],'seed':x['seed'],
        'base_xy_rmse_m_s':m['base_xy_m_s']['all']['vector_rmse'],
        'yaw_rmse_rad_s':m['base_yaw_rad_s']['all']['vector_rmse'],
        'ee_raw_rmse_m':m['ee_raw_m']['all']['vector_rmse'],
        'ee_offset_rmse_m':m['ee_offset_m']['all']['vector_rmse'],
        'force_zero_rmse_N':m['gripper_force_est_N']['zero_external']['vector_rmse'],
        'force_nonzero_rmse_N':m['gripper_force_est_N']['nonzero_external']['vector_rmse'],
        'resets_main':z['resets_main'],'timeout':z['timeout'],'roll':z['roll'],'pitch':z['pitch'],'contact':z['contact'],
        'non_timeout_resets':z['resets_main']-z['timeout'],
        'external_nonzero_samples':x['exposure']['external_nonzero']})
with (args.reports/'per-seed-primary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Exported',len(rows),'groups')
