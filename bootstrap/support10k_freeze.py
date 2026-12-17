"""Freeze all three runs and their common source, including incomplete arm evidence."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
ROOT = CODE.parent
RUNS = ROOT/'runs'

from bootstrap.full_task_train import sha, write
from bootstrap.support10k_contract import (
    BASE, BASE_HEAD, CHECKPOINTS, END, EVALUATION_GROUPS, PREFIX, RECIPES, START,
    arm_prefix, verified_parent,
)

REPORTS = CODE/'docs/a2wz1-axle-def'
EXECUTION = '210b34c417336bb22513b8009e04818866b6956d'


def load(path):
    return json.loads(path.read_text())


def git(*args, cwd=CODE):
    return subprocess.check_output(['git',*args],cwd=cwd)


def copy(source, target):
    if source.is_dir():
        shutil.copytree(source,target)
    else:
        shutil.copy2(source,target)


def model(src, rel, iteration, expected):
    digest = sha(src)
    assert digest == expected, src
    return {'file':rel,'origin':str(src),'sha256':digest,'bytes':src.stat().st_size,'iteration':iteration}


def archive_arm(variant, stage, pipeline, analysis):
    out = stage/'results'/variant
    out.mkdir()
    (stage/'models'/variant).mkdir()
    for filename in ('training.json','groups.json','result.json'):
        if (analysis/filename).is_file():
            shutil.copy2(analysis/filename,out/filename)
    audit = RUNS/(arm_prefix(variant)+'-runtime-audit-01')/'result.json'
    if audit.is_file():
        shutil.copy2(audit,out/'runtime-audit.json')
    if pipeline['completed']:
        assert audit.is_file() and load(analysis/'result.json')['groups'] == EVALUATION_GROUPS

    selected = []
    archived = []
    launches = []
    for attempt in pipeline['attempts']:
        run = Path(attempt['run'])
        launch_path = run/'launch.json'
        if launch_path.is_file():
            launch = load(launch_path)
            assert launch['head'] == EXECUTION and launch['variant'] == variant
            launches.append({'run':run.name,'sha256':sha(launch_path),'head':launch['head'],
                             'checkpoint_sha256':launch['checkpoint_sha256'],'gpu_uuid':launch['gpu_uuid']})
        ledger = run/'checkpoints.jsonl'
        if attempt['mode'] == 'train' and ledger.is_file():
            records = {Path(item['file']): item for item in map(json.loads,ledger.read_text().splitlines())}
            for path, item in records.items():
                rel = str(Path('evidence')/run.name/'models'/path.name)
                record = model(path,rel,item['iteration'],item['sha256'])
                assert sha(stage/rel) == record['sha256']
                archived.append(record)
                if path.name in {f'model_{update}.pt' for update in (START,*CHECKPOINTS)}:
                    rel = str(Path('models')/variant/path.name)
                    shutil.copy2(path,stage/rel)
                    selected.append({**record,'file':rel})

    seq = [Path(item) for item in pipeline['evaluations'] if '-sequence90-' in item]
    video = None
    if seq:
        source = seq[0]/'sequence90s.mp4'
        qa = load(analysis/'video-qa'/'result.json')
        assert qa['frames_decoded'] == 2250 and sha(source) == qa['video_sha256']
        rel = f'video/{variant}-sequence90s.mp4'
        shutil.copy2(source,stage/rel)
        video = {'file':rel,'sha256':qa['video_sha256'],'frames':2250,'seconds':90}
    if pipeline['completed']:
        assert [entry['iteration'] for entry in selected] == [START,*CHECKPOINTS]
        assert len(launches) == EVALUATION_GROUPS+1 and video
    return {'variant':variant,'status':pipeline['phase'],'complete':pipeline['completed'],
            'groups':len(pipeline['evaluations']),'video':video,'launches':launches,
            'training':load(analysis/'training.json'),'models':{'selected':selected,'all_logged':archived}}


def main():
    delivery_id, comparison_name = sys.argv[1:]
    assert delivery_id.startswith(PREFIX+'-') and '/' not in delivery_id
    assert comparison_name.startswith(PREFIX+'-') and '/' not in comparison_name
    assert not git('status','--porcelain').strip()
    head = git('rev-parse','HEAD').decode().strip()
    branch = git('branch','--show-current').decode().strip()
    subprocess.run(['git','merge-base','--is-ancestor',EXECUTION,head],cwd=CODE,check=True)
    execution_root = ROOT/'code-unifp-axle-def-20261126'
    assert git('rev-parse','HEAD',cwd=execution_root).decode().strip() == EXECUTION
    worktree_status = git('status','--porcelain',cwd=execution_root).decode()
    assert not worktree_status
    reports = ('TASK.md','REWARD.md','REPORT.md','COMMANDS.md','FAILURES.md')
    assert all((REPORTS/name).is_file() for name in reports)
    out = ROOT/'deliveries'/delivery_id
    stage = out.with_name('.staging-'+delivery_id)
    receipt_path = out.with_name(delivery_id+'.receipt.json')
    assert not any(path.exists() for path in (out,stage,receipt_path))
    comparison = RUNS/comparison_name
    overall = load(comparison/'summary.json')
    watcher = load(RUNS/(PREFIX+'-analysis-watcher.json'))
    assert watcher['phase'] == 'ready_for_review'
    pipelines = {variant:load(RUNS/(arm_prefix(variant)+'-pipeline.json')) for variant in RECIPES}
    original,parent = verified_parent(ROOT,sha)
    for variant,state in pipelines.items():
        assert state['input']==parent and (state['completed'] or state['phase']=='stopped_for_handback')
        assert len(state['evaluations']) == overall['group_counts'][variant]
    complete = all(state['completed'] for state in pipelines.values())
    assert complete != delivery_id.startswith(PREFIX+'-stopped-')
    paths = sorted(path for path in RUNS.iterdir() if path.name.startswith(PREFIX+'-') and not path.name.endswith('.tmp'))
    size = sum(p.stat().st_size for root in paths for p in (root.rglob('*') if root.is_dir() else [root]) if p.is_file())
    assert shutil.disk_usage(out.parent).free > size + 5*1024**3
    stage.mkdir()
    for part in ('source','evidence','report','results','models','video'):
        (stage/part).mkdir()
    for path in paths:
        copy(path,stage/'evidence'/path.name)
    for name in reports:
        shutil.copy2(REPORTS/name,stage/'report'/name)
    for name in ('TABLES.md','WHEEL_POSE.md','summary.json'):
        shutil.copy2(comparison/name,stage/'results'/name)
    input_record = model(original,'models/input_B_model_6000.pt',START,parent['checkpoint_sha256'])
    shutil.copy2(original,stage/input_record['file'])
    arms = {variant:archive_arm(variant,stage,state,Path(watcher['arms'][variant]['analysis']))
            for variant,state in pipelines.items()}
    videos = {variant:item['video'] for variant,item in arms.items() if item['video']}
    models = {variant:item.pop('models') for variant,item in arms.items()}
    launches = {variant:item.pop('launches') for variant,item in arms.items()}
    write(stage/'models/INDEX.json',{'input':input_record,'arms':models})
    subprocess.run(['git','bundle','create',str(stage/'source/project.bundle'),branch],cwd=CODE,check=True)
    write(stage/'source/state.json', {'delivery_head':head,'execution_head':EXECUTION,'report_branch':branch,
        'execution_worktree_status_at_freeze':worktree_status,'launch_bindings':launches,
        'tracked_sha256':{name:sha(CODE/name) for name in git('ls-files','-z').decode().split('\0') if name}})
    (stage/'source/base-to-execution.patch').write_bytes(git('diff',BASE_HEAD,EXECUTION,'--binary'))
    (stage/'source/execution-to-delivery.patch').write_bytes(git('diff',EXECUTION,head,'--binary'))
    (stage/'source/worktree.patch').write_bytes(git('diff','HEAD','--binary',cwd=execution_root))
    write(stage/'PREVIOUS_DELIVERY.json',parent)
    write(stage/'INDEX.json', {'delivery_id':delivery_id,'server_path':str(out),
        'local_path':'/Users/yu/Data/unifp/deliveries/'+delivery_id,
        'parent_delivery':BASE,'baseline_head':BASE_HEAD,'delivery_head':head,'execution_head':EXECUTION,
        'input':input_record,'scope_complete':complete,'arms':arms,'video':videos,
        'actual_additional_updates':sum(item['training'].get('additional_ledger_updates',0) for item in arms.values()),
        'actual_evaluation_groups':sum(item['groups'] for item in arms.values()),
        'authorized_updates':(END-START)*len(RECIPES),'authorized_groups':EVALUATION_GROUPS*len(RECIPES),
        'report':'report/REPORT.md','models_index':'models/INDEX.json','source_bundle':'source/project.bundle',
        'freeze_argv':sys.argv,'independent_review':'awaiting user transfer'})
    write(stage/'COVERAGE.json',{'server':'All current raw runs, configurations, checkpoints, SHA, video, source, logs and failed evidence.',
         'local':'Lightweight reports, result tables and bindings, source delta, and the requested recordings.',
         'reference':'Frozen parent evaluations reused only. Matching B iterations M7000, M8000 and M9000. Final parent B M9000 versus current M10000 is descriptive.',
         'training':'One training seed for each arm; original per-step force aggregates and eight sampled environments at the last control step per PPO update.',
         'geometry':'Control-boundary URDF proxy using original heightfield, alongside wheel net contact forces.'})
    material = ['INDEX.json','COVERAGE.json','PREVIOUS_DELIVERY.json','models/INDEX.json','source/state.json',
                'source/base-to-execution.patch','source/worktree.patch',f'evidence/{PREFIX}-cpu-01/result.json']
    material += [str(p.relative_to(stage)) for folder in ('report','results') for p in (stage/folder).rglob('*') if p.is_file()]
    material += [item['file'] for item in videos.values()]
    write(stage/'LOCAL_MATERIALS.json',{'files':{name:{'bytes':(stage/name).stat().st_size,'sha256':sha(stage/name)}
                                                   for name in sorted(material)}})
    manifest = [f'{sha(path)}  {path.relative_to(stage)}' for path in sorted(stage.rglob('*')) if path.is_file()]
    (stage/'MANIFEST.sha256').write_text('\n'.join(manifest)+'\n')
    receipt = {'delivery_id':delivery_id,'delivery_head':head,'index_sha256':sha(stage/'INDEX.json'),
               'manifest_sha256':sha(stage/'MANIFEST.sha256'),'payload_files':len(manifest),'created_unix':time.time()}
    stage.rename(out)
    write(receipt_path,receipt)
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
