#!/usr/bin/env python3
"""Freeze first-baseline evidence after numerical work stops; never edits prior packages."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
CODE=Path(__file__).resolve().parents[1]
ROOT=CODE.parent
ID='unifp-baseline10k-20261114'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def dump(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
def contains(path,needle):
    carry=b''
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            data=carry+chunk
            if needle in data:return True
            carry=data[-len(needle):]
    return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--reports',type=Path,required=True);args=p.parse_args()
    suite=ROOT/'runs'/ID
    data=json.loads((suite/'suite.json').read_text())
    assert data['state'] in ['completed','stopped']
    audit=json.loads((args.reports/'audit.json').read_text())
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=CODE)
    target=ROOT/'deliveries'/ID
    receipt=target.with_name(ID+'.RECEIPT.json')
    assert not target.exists() and not receipt.exists()
    target.mkdir()
    mappings=[]
    def copy(source,relative):
        destination=target/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        if source.is_dir():shutil.copytree(source,destination,symlinks=True)
        else:shutil.copy2(source,destination)
        mappings.append({'original':str(source),'frozen':relative})
    copy(suite,'raw/suite')
    for attempt in data['attempts']:
        r=Path(attempt['run']);copy(r,'raw/runs/'+r.name)
    copy(args.reports,'reports')
    for name in ['environment.json','dependency-lock.txt','elf-relocation.json','environment-copy.json','source-manifest.json']:
        copy(ROOT/'reports'/name,'environment/'+name)
    execution_heads=sorted({a['execution_head'] for a in data['attempts']})
    for head in execution_heads:
        folder=target/'source-execution'/head;folder.mkdir(parents=True)
        archive=ROOT/'tmp'/(ID+'-'+head+'.tar')
        subprocess.run(['git','archive','--format=tar','--output='+str(archive),head],cwd=CODE,check=True)
        with tarfile.open(archive) as tar:tar.extractall(folder)
        archive.unlink()
    subprocess.run(['git','bundle','create',str(target/'source-history.bundle'),'--all'],cwd=CODE,check=True)
    for head in execution_heads:
        (target/('execution-'+head+'.patch')).write_bytes(subprocess.check_output(
            ['git','diff',data['base_head'],head,'--binary'],cwd=CODE))
    for name in ['summarize_baseline.py','freeze_baseline.py']:
        copy(CODE/'bootstrap'/name,'tools/'+name)
    (target/'server-worktree.patch').write_bytes(subprocess.check_output(['git','diff','HEAD','--binary'],cwd=CODE))
    (target/'server-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=CODE))
    processes=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],text=True)
    active=[line for line in processes.splitlines() if '/data/zyf/unifp/' in line and any(x in line for x in ['bootstrap/train.py','bootstrap/launch.py','bootstrap/run_baseline.py'])]
    assert not active,active
    (target/'final-project-processes.txt').write_text('\n'.join(active)+'\n')
    (target/'gpu-final.csv').write_bytes(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv']))
    (target/'disk-final.txt').write_bytes(subprocess.check_output(['df','-h',str(ROOT)]))
    binding={'state':'EXECUTION_COMPLETE_PENDING_INDEPENDENT_REVIEW','suite_state':data['state'],
             'created_at':datetime.now(timezone.utc).isoformat(),'base_head':data['base_head'],
             'execution_heads':execution_heads,
             'delivery_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
             'num_envs':4096,'seed':1,'target_completed_updates':10000,
             'actual_completed_updates':audit['actual_completed_updates'],
             'cumulative_executed_updates':data['cumulative_executed_updates'],
             'cumulative_gpu_child_seconds':data['cumulative_gpu_child_seconds'],
             'tracking':'SwanLab cloud; user replaced W&B',
             'server_worktree_clean':True,'environment_copied':False,
             'local_coverage':'Sparse reports, indices, verification metadata and manifests; raw checkpoints/logs remain server-only',
             'prior_delivery':str(ROOT/'deliveries/unifp-resume-fix-20261114')}
    dump(target/'binding.json',binding)
    models=json.loads((args.reports/'checkpoint-audit.json').read_text())
    for m in models:m['frozen']='raw/runs/'+str(Path(m['file']).relative_to(ROOT/'runs'))
    dump(target/'INDEX.json',{'package':str(target),'state':binding['state'],
        'read_first':['reports/RESULTS.md','reports/audit.json','binding.json','reports/COMMANDS.md'],
        'models':models,'mappings':mappings,'tracking':audit['tracking'],
        'local_delivery':'/Users/yu/Data/unifp/deliveries/'+ID,
        'review_rule':'New independent reviews directory; never modify this package'})
    (target/'HANDOFF.md').write_text('# UniFP 首段训练基线交付\n\n先读 reports/RESULTS.md、reports/audit.json、binding.json 与 INDEX.json。任务结果以实际完成数及原始记录为准。全量检查点、PhysX施力张量、SwanLab备份及日志留服务器raw/；本地为轻量覆盖。校验MANIFEST.sha256并与包外RECEIPT.json核对。此包只读，不回写；等待用户转交独立审查，不自动进入评测或下一阶段。\n')
    # Credentials are outside every copied root; also reject accidental log leakage.
    secret=(ROOT/'.private/swanlab-api-key').read_bytes().strip()
    assert len(secret)>10
    assert not any(p.is_symlink() for p in target.rglob('*'))
    payload=sorted(p for p in target.rglob('*') if p.is_file())
    for f in payload:
        if contains(f,secret):raise RuntimeError('Credential material found in output file: '+str(f.relative_to(target)))
    manifest=target/'MANIFEST.sha256'
    manifest.write_text(''.join(sha(f)+'  '+str(f.relative_to(target))+'\n' for f in payload))
    subprocess.run(['sha256sum','--quiet','-c','MANIFEST.sha256'],cwd=target,check=True)
    for f in target.rglob('*'):f.chmod(f.stat().st_mode & ~0o222)
    target.chmod(target.stat().st_mode & ~0o222)
    value={**binding,'package':str(target),'manifest_sha256':sha(manifest),
           'verified_payload_files':len(payload),'total_bytes_including_manifest':sum(f.stat().st_size for f in payload)+manifest.stat().st_size,
           'write_permissions_removed':True,'symlinks':0,'credentials_excluded':True}
    dump(receipt,value);receipt.chmod(0o444)
    print(json.dumps(value,indent=2))
if __name__=='__main__':main()
