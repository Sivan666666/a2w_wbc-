#!/usr/bin/env python3
"""Explicit source upload / small report download. Run locally; no training data sync."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

CODE = pathlib.Path(__file__).resolve().parents[1]
REMOTE = '/data/zyf/unifp/code'
REPORT_FILES = ['PREPARATION.md', 'preflight.json', 'environment.json',
                'source-protection.json', 'source-manifest.json', 'dependency-lock.txt',
                'elf-relocation.json', 'launcher-checks.json', 'environment-copy.json']


def source_files():
    raw = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=CODE)
    return sorted(set(p.decode() for p in raw.split(b'\0') if p))


def isolated_upload(args):
    """Committed tracked-file bundle into an isolated checkout; never replace an unknown worktree."""
    import shlex,tempfile
    remote=args.remote_code;branch=args.branch
    if not remote or not remote.startswith('/data/zyf/unifp/code-') or not branch:
        raise ValueError('Explicit isolated project path and branch required')
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=CODE).strip()
    assert subprocess.check_output(['git','branch','--show-current'],cwd=CODE,text=True).strip()==branch
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()
    names=subprocess.check_output(['git','ls-files','-z'],cwd=CODE).decode().split('\0')
    manifest={'head':head,'files':{n:hashlib.sha256((CODE/n).read_bytes()).hexdigest() for n in names if n}}
    bundle=pathlib.Path(tempfile.gettempdir())/('unifp-reward10k-'+head+'.bundle');dest='/data/zyf/unifp/tmp/'+bundle.name
    if args.dry_run:print(json.dumps({'remote':remote,'branch':branch,'head':head,'tracked_files':len(manifest['files'])}));return
    subprocess.run(['git','bundle','create',str(bundle),branch],cwd=CODE,check=True)
    ssh=['ssh','-o','ControlMaster=no','-o','ControlPath=none','-o','BatchMode=yes','-o','ConnectTimeout=15','pro5000']
    subprocess.run(['scp','-o','ControlMaster=no','-o','ControlPath=none',str(bundle),'pro5000:'+dest],check=True)
    q=shlex.quote
    script='set -e\nif [ -e '+q(remote)+' ]; then\n test -z "$(git -C '+q(remote)+' status --porcelain)"\n test "$(git -C '+q(remote)+' branch --show-current)" = '+q(branch)+'\n git -C '+q(remote)+' pull --ff-only '+q(dest)+' '+q(branch)+'\nelse\n git clone -b '+q(branch)+' '+q(dest)+' '+q(remote)+'\nfi'
    subprocess.run(ssh+[script],check=True)
    verifier="import json,pathlib,hashlib,subprocess,sys; m=json.load(sys.stdin); p=pathlib.Path("+repr(remote)+"); assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=p,text=True).strip()==m['head']; assert not subprocess.check_output(['git','status','--porcelain'],cwd=p).strip(); assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in m['files'].items()); pathlib.Path('/data/zyf/unifp/reports/reward10k-source-'+m['head']+'.json').write_text(json.dumps(m,indent=2)); print('Verified',len(m['files']),'files',m['head'])"
    subprocess.run(ssh+['python3 -c '+q(verifier)],input=json.dumps(manifest),text=True,check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('direction', choices=['upload', 'reports', 'isolated-upload'])
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--remote-code')
    p.add_argument('--branch')
    args = p.parse_args()
    if args.direction == 'isolated-upload':
        isolated_upload(args)
        return
    if args.direction == 'upload':
        if not args.dry_run and subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE):
            sys.exit('Commit local source changes before upload.')
        remote_head = None
        names = source_files()
        manifest = {'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip(),
                    'files': {n: hashlib.sha256((CODE / n).read_bytes()).hexdigest() for n in names if (CODE / n).is_file()}}
        data = b''.join(n.encode() + b'\0' for n in names)
        cmd = ['rsync', '-az', '--timeout=45', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3', '--from0', '--files-from=-', '--exclude-from=' + str(CODE / 'bootstrap/transfer-excludes.txt')]
        if args.dry_run:
            cmd += ['--dry-run', '--itemize-changes']
        else:
            check = "if [ -d /data/zyf/unifp/code/.git ]; then test -z \"$(git -C /data/zyf/unifp/code status --porcelain)\" || exit 2; git -C /data/zyf/unifp/code rev-parse HEAD; fi; mkdir -p /data/zyf/unifp/code /data/zyf/unifp/reports /data/zyf/unifp/tmp"
            remote_head = subprocess.check_output(['ssh', 'pro5000', check], text=True).strip() or None
        cmd += [str(CODE) + '/', 'pro5000:' + REMOTE + '/']
        subprocess.run(cmd, input=data, check=True)
        if not args.dry_run:
            # Send only local Git history; never fetch remote runtime files into Git.
            if remote_head != manifest['head']:
                revisions = ['--all']
                if remote_head and subprocess.run(['git', 'merge-base', '--is-ancestor', remote_head, 'HEAD'], cwd=CODE).returncode == 0:
                    revisions = ['reproduce/unifp-bootstrap', '^' + remote_head]
                history = subprocess.Popen(['git', 'bundle', 'create', '-'] + revisions, cwd=CODE, stdout=subprocess.PIPE)
                result = subprocess.run(['ssh', 'pro5000', 'cat > /data/zyf/unifp/tmp/source.bundle'], stdin=history.stdout)
                history.stdout.close()
                if history.wait() or result.returncode:
                    raise RuntimeError('Git history transfer failed')
                setup = "set -e\n" + "\n".join([
                    'git -C /data/zyf/unifp/code init -q',
                    'git -C /data/zyf/unifp/code fetch -q /data/zyf/unifp/tmp/source.bundle +refs/heads/reproduce/unifp-bootstrap:refs/remotes/bootstrap/local',
                    'git -C /data/zyf/unifp/code symbolic-ref HEAD refs/heads/reproduce/unifp-bootstrap',
                    'git -C /data/zyf/unifp/code reset --mixed refs/remotes/bootstrap/local',
                    'git -C /data/zyf/unifp/code remote get-url origin >/dev/null 2>&1 || git -C /data/zyf/unifp/code remote add origin https://github.com/unified-force/UniFP.git',
                    'rm /data/zyf/unifp/tmp/source.bundle'])
                subprocess.run(['ssh', 'pro5000', setup], check=True)
            verifier = """import sys,json,pathlib,hashlib,subprocess
m=json.load(sys.stdin); root=pathlib.Path('/data/zyf/unifp/code')
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()==m['head']
bad=[n for n,h in m['files'].items() if not (root/n).is_file() or hashlib.sha256((root/n).read_bytes()).hexdigest()!=h]
# Git objects are the independent, checksummed source for a clean committed upload.
# Repair only files whose committed blob matches the exact requested SHA256.
for n in bad:
    blob=subprocess.check_output(['git','show','HEAD:'+n],cwd=root)
    assert hashlib.sha256(blob).hexdigest()==m['files'][n],n
    subprocess.run(['git','restore','--source=HEAD','--worktree','--',n],cwd=root,check=True)
assert all((root/n).is_file() and hashlib.sha256((root/n).read_bytes()).hexdigest()==h for n,h in m['files'].items())
assert not subprocess.check_output(['git','status','--porcelain'],cwd=root)
m['transport_repairs_from_committed_blobs']=bad
pathlib.Path('/data/zyf/unifp/reports/source-manifest.json').write_text(json.dumps(m,indent=2)+'\\n')
print('Verified',len(m['files']),'source files and HEAD',m['head'])"""
            import shlex
            subprocess.run(['ssh', 'pro5000', 'python3 -c ' + shlex.quote(verifier)], input=json.dumps(manifest).encode(), check=True)
    else:
        # Fixed allowlist with size checks; no recursive rsync of runs or reports.
        query = "import pathlib,json; r=pathlib.Path('/data/zyf/unifp/reports'); print(json.dumps({n:(r/n).stat().st_size for n in " + repr(REPORT_FILES) + " if (r/n).is_file()}))"
        import shlex
        sizes = json.loads(subprocess.check_output(['ssh', 'pro5000', 'python3 -c ' + shlex.quote(query)], text=True))
        if any(v > 2 * 1024 * 1024 for v in sizes.values()) or sum(sizes.values()) > 8 * 1024 * 1024:
            sys.exit('Report allowlist exceeds small-report budget; inspect explicitly.')
        print(json.dumps(sizes, indent=2))
        if not args.dry_run:
            target = CODE / 'docs' / 'bootstrap'
            target.mkdir(parents=True, exist_ok=True)
            names = b''.join(name.encode() + b'\0' for name in sizes)
            subprocess.run(['rsync', '-az', '--timeout=45', '-e',
                            'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3',
                            '--from0', '--files-from=-', 'pro5000:/data/zyf/unifp/reports/', str(target) + '/'],
                           input=names, check=True, timeout=90)


if __name__ == '__main__':
    main()
