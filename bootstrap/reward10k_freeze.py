"""Freeze a new complete delivery after measured report review; never edits older packages."""
import os,sys,json,hashlib,shutil,subprocess,time
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent
PREFIX='a2wz1-reward10k';BASE='a2wz1-physical-rand10k-20261124'
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''

def read(p):return json.loads(Path(p).read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def git(*args):return subprocess.check_output(['git',*args],cwd=CODE)
def copy(p,q):
    if p.is_dir():shutil.copytree(p,q)
    else:shutil.copy2(p,q)

def main():
    delivery_id=sys.argv[1];assert delivery_id.startswith(PREFIX+'-') and '/' not in delivery_id
    out=ROOT/'deliveries'/delivery_id;assert not out.exists()
    assert not git('status','--porcelain').strip()
    head=git('rev-parse','HEAD').decode().strip()
    pipeline=read(ROOT/'runs'/(PREFIX+'-pipeline.json'))
    post=read(ROOT/'runs'/(PREFIX+'-postprocess.json'))
    audit=read(ROOT/'runs'/(PREFIX+'-completion-audit-01/result.json'))
    qa=read(ROOT/'runs'/(PREFIX+'-video-qa-01/result.json'))
    assert pipeline['completed'] and post['completed'] and audit['passed'] and qa['passed']
    assert len(pipeline['evaluations'])==len(pipeline['analyses'])==15 and audit['updates']==10000
    assert qa['frames_decoded']==2250
    assert read(ROOT/'runs'/(PREFIX+'-runtime-contract-audit-01/result.json'))['passed']
    reports=CODE/'docs/a2wz1-reward10k'
    for n in ('REPORT.md','DIFFERENCES.md','CONFIG.md','COMMANDS.md','RECOVERY.md','DECISION.json','REWARD_MAPPING.md'):assert (reports/n).is_file()
    decision=read(reports/'DECISION.json')
    assert decision['based_on_completed_evidence'] and decision['adoption_recommendation'] in ('NOT_RECOMMENDED','RECOMMENDED_WITH_LIMITATIONS')
    train=Path(pipeline['training_run']);video=Path(pipeline['evaluations'][-1])/'sequence90s.mp4'
    assert read(train/'status.json')['reason']=='completed'
    assert sha(video)==qa['video_sha256']
    # Verify immutable baseline's index and manifest against its external receipt.
    prior=ROOT/'deliveries'/BASE;receipt_path=prior.parent/(BASE+'.receipt.json');prior_receipt=read(receipt_path)
    assert sha(prior/'INDEX.json')==prior_receipt['index_sha256'] and sha(prior/'MANIFEST.sha256')==prior_receipt['manifest_sha256']
    paths=[p for p in (ROOT/'runs').iterdir() if p.name.startswith(PREFIX) and not p.name.endswith('.lock') and 'freeze' not in p.name]
    size=sum(p.stat().st_size for root in paths for p in (root.rglob('*') if root.is_dir() else [root]) if p.is_file())
    assert shutil.disk_usage(ROOT).free>size+5*1024**3
    out.mkdir()
    for n in ('source','evidence','models','video','results'):(out/n).mkdir()
    shutil.copytree(reports,out/'report')
    for p in paths:copy(p,out/'evidence'/p.name)
    for name,dest in [('training-report-01','training'),('tables-01','evaluation'),('contact-tables-01','contact'),('posture-01','posture')]:
        shutil.copytree(ROOT/'runs'/(PREFIX+'-'+name),out/'results'/dest)
    shutil.copy2(video,out/'video/sequence90s.mp4')
    models=[]
    records={x['file']:x for x in map(json.loads,(train/'checkpoints.jsonl').read_text().splitlines())}
    for p in sorted((train/'models').glob('*.pt')):
        digest=sha(p);assert digest==records[str(p)]['sha256']
        models.append(dict(file='evidence/'+train.name+'/models/'+p.name,iteration=records[str(p)]['iteration'],sha256=digest,bytes=p.stat().st_size))
    selected_models=[]
    for model in audit['models']:
        p=Path(model['path']);assert sha(p)==model['sha256']
        shutil.copy2(p,out/'models'/p.name)
        selected_models.append({**model,'file':'models/'+p.name})
    write(out/'models/INDEX.json',{'required_checkpoints_and_initial':selected_models,'all_saved_models':models})
    subprocess.run(['git','bundle','create',str(out/'source/project.bundle'),git('branch','--show-current').decode().strip()],cwd=CODE,check=True)
    tracked={n:sha(CODE/n) for n in git('ls-files','-z').decode().split('\0') if n}
    execution=read(train/'launch.json')['head'];eval_heads=sorted({read(Path(p)/'launch.json')['head'] for p in pipeline['evaluations']})
    write(out/'source/state.json',{'head':head,'branch':git('branch','--show-current').decode().strip(),'worktree_status':'','training_execution_head':execution,'evaluation_execution_heads':eval_heads,'tracked_sha256':tracked})
    (out/'source/worktree.patch').write_bytes(git('diff','HEAD','--binary'))
    (out/'source/base-to-delivery.patch').write_bytes(git('diff','d94aecd','HEAD','--binary'))
    (out/'source/research-changes.patch').write_bytes(git('diff','d94aecd',execution,'--','legged_gym','bootstrap/full_task_train.py','bootstrap/full_task_eval.py'))
    (out/'source/execution-to-delivery.patch').write_bytes(git('diff',execution,'HEAD','--binary'))
    shutil.copy2(__file__,out/'source/freeze_delivery.py')
    write(out/'PREVIOUS_DELIVERY.json',{'delivery_id':BASE,'server_path':str(prior),'receipt_sha256':sha(receipt_path),'relation':'Read-only descriptive comparison; same checkpoint updates and protocol; not strictly paired trajectories'})
    index={'delivery_id':delivery_id,'server_path':str(out),'local_path':'/Users/yu/Data/unifp/deliveries/'+delivery_id,'baseline_head':git('rev-parse','d94aecd').decode().strip(),'pipeline_baseline_reference':pipeline['baseline_head'],'delivery_head':head,'training_execution_head':execution,'evaluation_execution_heads':eval_heads,'training':{'updates':10000,'num_envs':4096,'seed':1,'online_samples':983040000,'first_force_update':8001},'evaluation':{'groups':15,'checkpoints':[2000,4000,6000,8000,10000],'regular_groups':14,'regular_num_envs':64,'regular_seconds':60,'warmup_seconds':5,'sequence_num_envs':32,'sequence_seconds':90,'video_frames':2250},'decision':decision,'report':'report/REPORT.md','models_index':'models/INDEX.json','raw_evidence':'evidence/','source_bundle':'source/project.bundle','video':{'file':'video/sequence90s.mp4','sha256':sha(video)},'final_model':{'file':'models/model_10000.pt','sha256':next(m['sha256'] for m in selected_models if m['iteration']==10000)},'runtime_contract_audit':'evidence/'+PREFIX+'-runtime-contract-audit-01/result.json','independent_review':'pending user transfer','freeze_argv':sys.argv,'completion':'Authorized budget completed; no automatic performance pass'}
    write(out/'INDEX.json',index)
    write(out/'COVERAGE.json',{'server':'All current-task raw runs, periodic and required checkpoints, original evaluation NPZ, force exposure, actual randomization samples, failures, video, commands and source history','local':'Reports, derived tables/figures, indexes, manifests, selected audit summaries and requested video; full raw evidence and weights remain on server','training_raw':'All control-step aggregate force exposure; 8 environments sampled at final control step of each update','evaluation_raw':'Every control boundary in all 15 groups; finite substep peaks and native contact pairs not captured','comparison':'Same-iteration checkpoints, same protocol and environment; combined reward adaptation, no trajectory-pairing claim','cleanup':'No cleanup performed in this task','old_frozen_evidence_modified':False})
    export=['INDEX.json','COVERAGE.json','PREVIOUS_DELIVERY.json','models/INDEX.json','source/state.json','source/worktree.patch','source/research-changes.patch','video/sequence90s.mp4']
    export += [str(p.relative_to(out)) for folder in ('report','results') for p in (out/folder).rglob('*') if p.is_file()]
    for rel in ('pipeline.json','postprocess.json','environment.json','completion-audit-01/result.json','force-audit-01/result.json','video-qa-01/result.json','cpu-01/result.json','initial-network-check.json','runtime-contract-audit-01/result.json','reward-formula-audit-01/result.json'):
        export.append('evidence/'+PREFIX+'-'+rel)
    write(out/'LOCAL_MATERIALS.json',{'scope':'Sparse lightweight export; manifest/receipt copied separately','files':{n:{'bytes':(out/n).stat().st_size,'sha256':sha(out/n)} for n in sorted(set(export))}})
    manifest=[sha(p)+'  '+str(p.relative_to(out)) for p in sorted(out.rglob('*')) if p.is_file()]
    (out/'MANIFEST.sha256').write_text('\n'.join(manifest)+'\n')
    receipt={'delivery_id':delivery_id,'delivery_head':head,'index_sha256':sha(out/'INDEX.json'),'manifest_sha256':sha(out/'MANIFEST.sha256'),'payload_files':len(manifest),'created_unix':time.time()}
    write(out.parent/(delivery_id+'.receipt.json'),receipt)
    print(json.dumps(receipt))

if __name__=='__main__':main()
