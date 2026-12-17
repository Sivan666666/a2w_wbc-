"""Wait for each authorized experiment and process its retained evidence on CPU."""

import json
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from bootstrap.full_task_train import write
from bootstrap.support10k_contract import PREFIX, RECIPES, arm_prefix

RUNS = CODE.parent/'runs'


def read(path):
    return json.loads(path.read_text())


def analyze(variant, state, record, watcher, all_status):
    prefix = arm_prefix(variant)
    analysis = RUNS/(prefix+'-analysis-01')
    command = [sys.executable, '-B', str(CODE/'bootstrap/support10k_analysis.py'), variant, str(analysis)]
    audit = RUNS/(prefix+'-runtime-audit-01')
    audit_command = [sys.executable, '-B', str(CODE/'bootstrap/support10k_runtime_audit.py'), variant, str(audit)]
    record['phase'] = 'postprocessing'
    write(watcher, all_status)
    for argv in ([command,audit_command] if state['completed'] else [command]):
        item = {'argv':argv,'started_unix':time.time()}
        record['commands'].append(item)
        status = subprocess.run(argv,cwd=CODE)
        item.update(exit_code=status.returncode, finished_unix=time.time())
        if status.returncode:
            record['phase'] = 'analysis_failed'
            write(watcher, all_status)
            return
    record.update(phase='ready_for_review', analysis=str(analysis))
    write(watcher,all_status)


def main():
    launcher = read(RUNS/(PREFIX+'-pipeline-launch.json'))
    assert set(launcher['arms']) == set(RECIPES)
    watcher = RUNS/(PREFIX+'-analysis-watcher.json')
    assert not watcher.exists()
    status = {'phase':'waiting_for_pipeline','started_unix':time.time(),
              'arms':{variant:{'phase':'waiting','commands':[]} for variant in RECIPES}}
    write(watcher,status)
    while any(arm['phase']=='waiting' for arm in status['arms'].values()):
        for variant,record in status['arms'].items():
            if record['phase'] != 'waiting':
                continue
            state_path = RUNS/(arm_prefix(variant)+'-pipeline.json')
            pid = launcher['arms'][variant]['pid']
            active = Path(f'/proc/{pid}/cmdline')
            state = read(state_path) if state_path.is_file() else {}
            if state.get('completed') or state.get('phase')=='stopped_for_handback':
                analyze(variant,state,record,watcher,status)
            elif not active.is_file() or b'support10k_pipeline.py' not in active.read_bytes():
                record['phase'] = 'pipeline_process_lost'
                write(watcher,status)
        if any(arm['phase']=='waiting' for arm in status['arms'].values()):
            time.sleep(30)
    status['finished_unix'] = time.time()
    if any(arm['phase']!='ready_for_review' for arm in status['arms'].values()):
        status['phase'] = 'analysis_failed'
        write(watcher,status)
        return 1
    command = [sys.executable,'-B',str(CODE/'bootstrap/support10k_tables.py'),str(RUNS/(PREFIX+'-comparison-01'))]
    status.update(phase='making_comparison',comparison_argv=command)
    write(watcher,status)
    result = subprocess.run(command,cwd=CODE)
    status.update(phase='ready_for_review' if result.returncode==0 else 'analysis_failed',
                  comparison_exit=result.returncode,finished_unix=time.time())
    write(watcher,status)
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
