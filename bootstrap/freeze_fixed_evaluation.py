#!/usr/bin/env python3
"""Freeze the authorized 12-group fixed-policy evaluation as a new read-only package."""
import argparse,hashlib,json,shutil,subprocess,tarfile
from datetime import datetime,timezone
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent;ID='unifp-fixed-eval-20261115'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def contains(path,needle):
    previous=b''
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            data=previous+chunk
            if needle in data:return True
            previous=data[-len(needle):]
    return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--reports',type=Path,required=True);args=p.parse_args()
    suite=ROOT/'runs'/ID;s=json.loads((suite/'suite.json').read_text())
    a=json.loads((args.reports/'audit.json').read_text())
    assert s['state']=='completed' and len(s['groups'])==12 and a['all_metrics_recomputed']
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
    for attempt in s['attempts']:
        path=Path(attempt['run'])
        if path.exists():copy(path,'raw/runs/'+path.name)
    copy(args.reports,'reports')
    inputs=[]
    for model in [8000,10000]:
        g=next(g for g in s['groups'].values() if g['model']==model)
        cfg=json.loads((Path(g['run'])/'effective-config.json').read_text())
        path=Path(cfg['checkpoint']);assert sha(path)==cfg['checkpoint_sha256']
        relative='inputs/models/model_%d.pt'%model;copy(path,relative)
        inputs.append({'model_completed_updates':model,'original':str(path),'frozen':relative,'sha256':sha(path)})
    dump(target/'inputs/model-sources.json',inputs)
    heads=sorted({t['head'] for t in s['attempts']})
    for head in heads:
        destination=target/'source-execution'/head;destination.mkdir(parents=True)
        archive=ROOT/'tmp'/(ID+'-'+head+'.tar')
        subprocess.run(['git','archive','--format=tar','--output='+str(archive),head],cwd=CODE,check=True)
        with tarfile.open(archive) as tar:tar.extractall(destination)
        archive.unlink()
        (target/('execution-'+head+'.patch')).write_bytes(subprocess.check_output(['git','diff',s['source_base'],head,'--binary'],cwd=CODE))
    subprocess.run(['git','bundle','create',str(target/'source-history.bundle'),'--all'],cwd=CODE,check=True)
    for name in ['summarize_fixed_evaluation.py','freeze_fixed_evaluation.py','export_eval_primary.py']:
        copy(CODE/'bootstrap'/name,'tools/'+name)
    for name in ['environment.json','dependency-lock.txt','source-manifest.json']:
        copy(ROOT/'reports'/name,'environment/'+name)
    (target/'server-worktree.patch').write_bytes(subprocess.check_output(['git','diff','HEAD','--binary'],cwd=CODE))
    (target/'server-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=CODE))
    processes=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],text=True)
    active=[line for line in processes.splitlines() if '/data/zyf/unifp/' in line and
            any(x in line for x in ['bootstrap/evaluate.py','bootstrap/launch.py','bootstrap/run_fixed_evaluation.py'])]
    assert not active,active
    (target/'final-project-processes.txt').write_text('\n'.join(active)+'\n')
    (target/'gpu-final.csv').write_bytes(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv']))
    (target/'disk-final.txt').write_bytes(subprocess.check_output(['df','-h',str(ROOT)]))
    binding={'state':'EXECUTION_COMPLETE_PENDING_INDEPENDENT_REVIEW','created_at':datetime.now(timezone.utc).isoformat(),
        'execution_heads':heads,'source_base':s['source_base'],
        'delivery_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
        'groups':12,'envs_per_group':64,'simulation_seconds_per_group':60,'warmup_seconds':5,
        'attempts':len(s['attempts']),'cumulative_gpu_child_seconds':s['cumulative_gpu_child_seconds'],
        'raw_samples_successful':2304000,'primary_samples_successful':2112000,
        'server_worktree_clean':True,'training_updates':0,'video_recording':False,
        'prior_delivery':str(ROOT/'deliveries/unifp-baseline10k-20261114'),
        'environment_coverage':'Metadata and package sources only; environment remains in project root',
        'local_coverage':'Sparse reports, plots, CSV summaries, index/binding, verification JSON and manifests; raw NPZ and weights are server-only'}
    dump(target/'binding.json',binding)
    dump(target/'INDEX.json',{'package':str(target),'state':binding['state'],
        'read_first':['reports/RESULTS.md','reports/PROTOCOL.md','reports/audit.json','reports/aggregate.csv'],
        'inputs':inputs,'groups':s['groups'],'mappings':mappings,'tracking':a['tracking'],
        'local_delivery':'/Users/yu/Data/unifp/deliveries/'+ID,
        'review_rule':'Use a new independent reviews directory; never modify this package'})
    (target/'HANDOFF.md').write_text('# 固定策略对照评测交付\n\n12组已完成，不追加训练或录像。先读reports/RESULTS.md、PROTOCOL.md、audit.json和INDEX.json。原始每步NPZ、终止原因、SwanLab备份、模型及执行源码留服务器；本地轻量。完整清单与包外回执共同校验。冻结后不回写，待用户交回方案对话独立审查，不自动下一阶段。\n')
    secret=(ROOT/'.private/swanlab-api-key').read_bytes().strip();assert len(secret)>10
    assert not any(p.is_symlink() for p in target.rglob('*'))
    payload=sorted(p for p in target.rglob('*') if p.is_file())
    for f in payload:
        if contains(f,secret):raise RuntimeError('Credential material found: '+str(f.relative_to(target)))
    manifest=target/'MANIFEST.sha256'
    manifest.write_text(''.join(sha(f)+'  '+str(f.relative_to(target))+'\n' for f in payload))
    subprocess.run(['sha256sum','--quiet','-c','MANIFEST.sha256'],cwd=target,check=True)
    for f in target.rglob('*'):f.chmod(f.stat().st_mode & ~0o222)
    target.chmod(target.stat().st_mode & ~0o222)
    result={**binding,'package':str(target),'manifest_sha256':sha(manifest),'verified_payload_files':len(payload),
        'total_bytes_including_manifest':sum(f.stat().st_size for f in payload)+manifest.stat().st_size,
        'write_permissions_removed':True,'symlinks':0,'credentials_excluded':True}
    dump(receipt,result);receipt.chmod(0o444);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
