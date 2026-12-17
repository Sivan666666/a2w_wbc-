#!/usr/bin/env python3
"""Freeze this completed repair suite into a new independently verifiable package."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone

CODE=Path(__file__).resolve().parents[1]
ROOT=CODE.parent
ID='unifp-resume-fix-20261114'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def dump(p,value):
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def main():
    suite=ROOT/'runs'/ID
    data=json.loads((suite/'suite.json').read_text())
    assert data['state']=='completed' and data['cumulative_gpu_child_seconds']<=600
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=CODE)
    target=ROOT/'deliveries'/ID
    assert not target.exists()
    receipt=target.with_name(ID+'.RECEIPT.json')
    assert not receipt.exists()
    target.mkdir()
    mappings=[]
    def copy(source,relative):
        destination=target/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        if source.is_dir():
            shutil.copytree(source,destination)
        else:
            shutil.copy2(source,destination)
        mappings.append({'original':str(source),'frozen':relative})
    copy(suite,'raw/suite')
    wandb=set()
    for attempt in data['attempts']:
        source=Path(attempt['run'])
        copy(source,'raw/runs/'+source.name)
        wandb.update(re.findall(r'/data/zyf/unifp/runs/wandb/wandb/offline-run-[A-Za-z0-9_-]+',
                               (source/'stdout.log').read_text(errors='replace')))
    for path in sorted(wandb):
        copy(Path(path),'raw/wandb/'+Path(path).name)
    copy(CODE/'docs/resume-fix-20261114','reports')
    for name in ['environment.json','dependency-lock.txt','elf-relocation.json','environment-copy.json','source-manifest.json']:
        copy(ROOT/'reports'/name,'environment/'+name)
    copy(ROOT/'third_party/isaacgym/python/isaacgym/__init__.py','environment/isaacgym-init.py')
    (target/'source').mkdir()
    archive=ROOT/'tmp'/(ID+'-source.tar')
    subprocess.run(['git','archive','--format=tar','--output='+str(archive),'HEAD'],cwd=CODE,check=True)
    with tarfile.open(archive) as tar:
        tar.extractall(target/'source')
    archive.unlink()
    subprocess.run(['git','bundle','create',str(target/'source-history.bundle'),'--all'],cwd=CODE,check=True)
    (target/'execution-source.patch').write_bytes(subprocess.check_output(
        ['git','diff','d26272a31fbf9eef12f7f858d7536d2c13aef977',data['head'],'--binary'],cwd=CODE))
    (target/'server-worktree.patch').write_bytes(subprocess.check_output(['git','diff','HEAD','--binary'],cwd=CODE))
    (target/'server-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=CODE))
    processes=subprocess.check_output(['ps','-eo','user,pid,ppid,etime,args'],text=True)
    (target/'final-project-processes.txt').write_text('\n'.join(line for line in processes.splitlines()
        if '/data/zyf/unifp/' in line and any(s in line for s in ['train.py','launch.py','run_resume_short.py']))+'\n')
    for name,command in [('gpu-final.csv',['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv']),
                          ('disk-final.txt',['df','-h',str(ROOT)])]:
        (target/name).write_bytes(subprocess.check_output(command))
    verify=json.loads((suite/'gpu-verification-a2/verification.json').read_text())
    for model in verify['checkpoints']:
        model['frozen'] = 'raw/runs/' + str(Path(model['file']).relative_to(ROOT/'runs'))
    binding={'state':'EXECUTION_COMPLETE_PENDING_INDEPENDENT_REVIEW','created_at':datetime.now(timezone.utc).isoformat(),
             'execution_head':data['head'],'cpu_execution_head':'8c18c7d790f23502f161fd9a23c5998e39da0c56',
             'delivery_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
             'prior_delivery':str(ROOT/'deliveries/stage2-20261114'),'gpu_budget_seconds':600,
             'gpu_child_seconds':data['cumulative_gpu_child_seconds'],'server_worktree_clean':True,
             'environment_coverage':'Metadata and package paths only; environment/SDK remains in project root',
             'local_coverage':'Reports, binding, index, server manifest and receipt, source patch; no weights or raw logs'}
    dump(target/'binding.json',binding)
    dump(target/'INDEX.json',{'package':str(target),'state':binding['state'],
          'read_first':['reports/RESULTS.md','reports/SEMANTICS.md','binding.json','raw/suite/cpu-a1/verification.json',
                        'raw/suite/gpu-verification-a2/verification.json'],
          'mappings':mappings,'models':verify['checkpoints'],
          'local_delivery':'/Users/yu/Data/unifp/deliveries/'+ID,
          'review_rule':'New independent reviews directory; never modify this package'})
    (target/'HANDOFF.md').write_text('# UniFP 恢复修复交付\n\n当轮实施和约定验证已完成，等待用户转交方案对话独立审查。先读 reports/RESULTS.md、reports/SEMANTICS.md、binding.json 与 INDEX.json。原始日志及全部检查点留服务器 raw/，本地为轻量覆盖。校验 MANIFEST.sha256 并核对包外 RECEIPT.json。无性能、录像、轨迹连续或下一阶段授权；冻结后不回写。\n')
    payload=sorted(p for p in target.rglob('*') if p.is_file())
    assert not any(p.is_symlink() for p in target.rglob('*'))
    manifest=target/'MANIFEST.sha256'
    manifest.write_text(''.join(sha(p)+'  '+str(p.relative_to(target))+'\n' for p in payload))
    subprocess.run(['sha256sum','--quiet','-c','MANIFEST.sha256'],cwd=target,check=True)
    for p in target.rglob('*'):
        p.chmod(p.stat().st_mode & ~0o222)
    target.chmod(target.stat().st_mode & ~0o222)
    value={'package':str(target),'manifest_sha256':sha(manifest),'verified_payload_files':len(payload),
           'total_bytes_including_manifest':sum(p.stat().st_size for p in payload)+manifest.stat().st_size,
           'write_permissions_removed':True,'symlinks':0,**binding}
    dump(receipt,value);receipt.chmod(0o444)
    print(json.dumps(value,indent=2,ensure_ascii=False))

if __name__=='__main__':
    main()
