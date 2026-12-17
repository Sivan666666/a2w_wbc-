#!/usr/bin/env python3
"""New immutable continuation delivery, including the frozen prior evaluation as evidence reuse."""
import argparse,hashlib,json,shutil,subprocess,tarfile
from datetime import datetime,timezone
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent;ID='unifp-cont20k-20261115'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def contains(p,needle):
    prior=b''
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            data=prior+b
            if needle in data:return True
            prior=data[-len(needle):]
    return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--reports',type=Path,required=True);args=p.parse_args()
    suite=ROOT/'runs'/ID;s=json.loads((suite/'suite.json').read_text());assert s['state']=='completed' and len(s['eval_groups'])==6
    a=json.loads((args.reports/'audit.json').read_text());assert a['model_completed_updates']==20000 and a['all_new_raw_recomputed']
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=CODE)
    target=ROOT/'deliveries'/ID;receipt=target.with_name(ID+'.RECEIPT.json')
    assert not target.exists() and not receipt.exists();target.mkdir()
    mappings=[]
    def copy(source,relative):
        dest=target/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        if source.is_dir():shutil.copytree(source,dest,symlinks=True)
        else:shutil.copy2(source,dest)
        mappings.append({'original':str(source),'frozen':relative})
    copy(suite,'raw/suite')
    for attempt in s['train_attempts']+s['eval_attempts']:
        path=Path(attempt['run'])
        if path.exists():copy(path,'raw/runs/'+path.name)
    copy(args.reports,'reports')
    initial=Path(s['initial_model']);assert sha(initial)==s['initial_sha256'];copy(initial,'inputs/model_10000.pt')
    final=Path(s['final_model_20000']['file']);assert sha(final)==s['final_model_20000']['sha256'];copy(final,'models/model_20000.pt')
    previous=ROOT/'deliveries/unifp-fixed-eval-20261115'
    assert sha(previous/'MANIFEST.sha256')==a['historical_manifest_sha256']
    copy(previous,'reference/previous-evaluation')
    copy(previous.with_name(previous.name+'.RECEIPT.json'),'reference/previous-evaluation.RECEIPT.json')
    copy(ROOT/'deliveries/unifp-baseline10k-20261114.RECEIPT.json','inputs/initial-training-delivery.RECEIPT.json')
    dump(target/'inputs/model-sources.json',{'10000':{'original':str(initial),'frozen':'inputs/model_10000.pt','sha256':sha(initial)},
        '20000':{'original':str(final),'frozen':'models/model_20000.pt','sha256':sha(final)},
        '8000':'reference/previous-evaluation/inputs/models/model_8000.pt'})
    heads=sorted({x['execution_head'] for x in s['train_attempts']+s['eval_attempts']})
    for head in heads:
        dest=target/'source-execution'/head;dest.mkdir(parents=True)
        archive=ROOT/'tmp'/(ID+'-'+head+'.tar')
        subprocess.run(['git','archive','--format=tar','--output='+str(archive),head],cwd=CODE,check=True)
        with tarfile.open(archive) as tar:tar.extractall(dest)
        archive.unlink()
        (target/('execution-'+head+'.patch')).write_bytes(subprocess.check_output(['git','diff',s['source_base'],head,'--binary'],cwd=CODE))
    subprocess.run(['git','bundle','create',str(target/'source-history.bundle'),'--all'],cwd=CODE,check=True)
    for name in ['summarize_continuation20k.py','plot_continuation20k.py','freeze_continuation20k.py','verify_continuation20k.py']:
        copy(CODE/'bootstrap'/name,'tools/'+name)
    for name in ['environment.json','dependency-lock.txt','source-manifest.json']:
        copy(ROOT/'reports'/name,'environment/'+name)
    (target/'server-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=CODE))
    (target/'server-worktree.patch').write_bytes(subprocess.check_output(['git','diff','HEAD','--binary'],cwd=CODE))
    processes=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],text=True)
    active=[x for x in processes.splitlines() if '/data/zyf/unifp/' in x and any(k in x for k in ['bootstrap/train.py','bootstrap/evaluate.py','bootstrap/launch.py','bootstrap/run_continuation20k.py'])]
    assert not active,active
    (target/'final-project-processes.txt').write_text('\n'.join(active)+'\n')
    (target/'gpu-final.csv').write_bytes(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv']))
    (target/'disk-final.txt').write_bytes(subprocess.check_output(['df','-h',str(ROOT)]))
    binding={'state':'EXECUTION_COMPLETE_PENDING_INDEPENDENT_REVIEW','created_at':datetime.now(timezone.utc).isoformat(),
        'source_base':s['source_base'],'execution_heads':heads,'delivery_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
        'initial_completed_updates':10000,'final_completed_updates':20000,'new_retained_updates':10000,
        'train_envs':4096,'train_seed':1,'train_attempts':len(s['train_attempts']),'eval_attempts':len(s['eval_attempts']),
        'new_eval_groups':6,'historical_eval_groups_reused':12,'wall_limit_seconds':None,
        'cumulative_train_gpu_seconds':s['cumulative_train_gpu_seconds'],'cumulative_eval_gpu_seconds':s['cumulative_eval_gpu_seconds'],
        'logged_training_updates_this_round':s['logged_train_updates'],'server_worktree_clean':True,
        'video_recording':False,'environment_copied':False,'old_evaluation_manifest_sha256':a['historical_manifest_sha256'],
        'local_coverage':'Sparse reports, CSV, plots, verification JSON, indices and manifests; full models/logs/time series remain server-only'}
    dump(target/'binding.json',binding)
    dump(target/'INDEX.json',{'package':str(target),'state':binding['state'],'read_first':['reports/RESULTS.md','reports/audit.json','reports/PROTOCOL.md','binding.json'],
        'mappings':mappings,'models':'inputs/model-sources.json','training_verification':'raw/suite/training-verified.json',
        'new_eval_groups':s['eval_groups'],'historical_reference':'reference/previous-evaluation',
        'local_delivery':'/Users/yu/Data/unifp/deliveries/'+ID,'review_rule':'Use a new independent review directory; never modify this package'})
    (target/'HANDOFF.md').write_text('# UniFP 续训20000及同协议评测\n\n训练与新增6组已完成；旧8000/10000结果与全量证据只读复用，未重跑旧模型。先读reports/RESULTS.md、audit.json、PROTOCOL.md和binding.json。新训练及评测原始证据在raw/，旧证据在reference/，模型及SHA在inputs/与models/。完整清单与包外回执校验，冻结后不回写；待用户转回独立审查，不自动下一阶段。\n')
    secret=(ROOT/'.private/swanlab-api-key').read_bytes().strip();assert len(secret)>10
    assert not any(x.is_symlink() for x in target.rglob('*'))
    files=sorted(x for x in target.rglob('*') if x.is_file())
    for f in files:
        if contains(f,secret):raise RuntimeError('Credential material found in '+str(f.relative_to(target)))
    manifest=target/'MANIFEST.sha256';manifest.write_text(''.join(sha(f)+'  '+str(f.relative_to(target))+'\n' for f in files))
    subprocess.run(['sha256sum','--quiet','-c','MANIFEST.sha256'],cwd=target,check=True)
    for x in target.rglob('*'):x.chmod(x.stat().st_mode & ~0o222)
    target.chmod(target.stat().st_mode & ~0o222)
    result={**binding,'package':str(target),'manifest_sha256':sha(manifest),'verified_payload_files':len(files),
        'total_bytes_including_manifest':sum(f.stat().st_size for f in files)+manifest.stat().st_size,
        'write_permissions_removed':True,'symlinks':0,'credentials_excluded':True}
    dump(receipt,result);receipt.chmod(0o444);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
