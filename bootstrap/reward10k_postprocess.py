"""Wait for the existing bounded pipeline, then perform only offline evidence analysis."""
import os, sys, json, time, subprocess, shlex, fcntl
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent
STATE=ROOT/'runs/a2wz1-reward10k-postprocess.json'

def write(x):
    p=STATE.with_suffix('.tmp');p.write_text(json.dumps(x,indent=2)+'\n');p.replace(STATE)

def main():
    assert not STATE.exists()
    state={'phase':'waiting_for_existing_pipeline','commands':[],'completed':False};write(state)
    try:
        while True:
            pipeline=json.loads((ROOT/'runs/a2wz1-reward10k-pipeline.json').read_text())
            if pipeline['phase']=='stopped_for_inspection':raise RuntimeError('Existing pipeline stopped; no additional runs')
            if pipeline['completed']:break
            time.sleep(30)
        assert len(pipeline['evaluations'])==len(pipeline['analyses'])==15
        state['phase']='offline_analysis';write(state)
        spec=ROOT/'runs/a2wz1-reward10k-report-spec.json'
        assert not spec.exists()
        spec.write_text(json.dumps({'training_attempts':[pipeline['training_run']],'analyses':pipeline['analyses']},indent=2)+'\n')
        jobs=[('reward10k_formula_audit.py',[pipeline['training_run'],str(ROOT/'runs/a2wz1-reward10k-reward-formula-audit-01')]),
              ('reward10k_runtime_audit.py',[str(ROOT/'runs/a2wz1-reward10k-runtime-contract-audit-01')]),
              ('full_task_force_audit.py',[pipeline['training_run'],str(ROOT/'runs/a2wz1-reward10k-force-audit-01')]),
              ('reward10k_completion_audit.py',[str(ROOT/'runs/a2wz1-reward10k-completion-audit-01')]),
              ('full_task_report.py',[str(spec),str(ROOT/'runs/a2wz1-reward10k-training-report-01')]),
              ('reward10k_report.py',[str(ROOT/'runs/a2wz1-reward10k-tables-01')]),
              ('reward10k_contact_tables.py',[str(ROOT/'runs/a2wz1-reward10k-contact-tables-01')]),
              ('reward10k_video_qa.py',[pipeline['evaluations'][-1],str(ROOT/'runs/a2wz1-reward10k-video-qa-01')])]
        for script,args in jobs:
            cmd='source '+shlex.quote(str(CODE/'bootstrap/activate.sh'))+' && '+shlex.join([str(ROOT/'envs/unifp/bin/python'),'-B',str(CODE/'bootstrap'/script),*args])
            entry={'script':script,'shell':cmd,'started':time.time()};state['commands'].append(entry);write(state)
            with (ROOT/'runs'/('a2wz1-reward10k-'+script+'.log')).open('wb') as f:
                proc=subprocess.run(['bash','-c',cmd],cwd=CODE,stdout=f,stderr=subprocess.STDOUT)
            entry.update(exit_code=proc.returncode,ended=time.time());write(state)
            assert proc.returncode==0,(script,proc.returncode)
        state.update(phase='awaiting_report_and_freeze',completed=True);write(state)
    except BaseException:
        import traceback
        state.update(phase='stopped_for_inspection',error=traceback.format_exc());write(state);raise

if __name__=='__main__':
    with (ROOT/'runs/a2wz1-reward10k-postprocess.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
