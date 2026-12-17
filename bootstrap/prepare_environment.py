#!/usr/bin/env python3
"""Server-only offline copy and relocation; never imports Gym or Torch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/data/zyf/unifp')
OLD = Path('/data/zyf/video2door')
SOURCE_ENV = OLD / '.repro/envs/b1z1-blackwell'
DEST_ENV = ROOT / 'envs/unifp'
SUPPORT = ROOT / 'support/blackwell'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def snapshot():
    rows = {}
    for root in [SOURCE_ENV, OLD / 'third_party/isaacgym', OLD / '.repro/blackwell']:
        for path in sorted(root.rglob('*')):
            if 'cache' in path.relative_to(root).parts:
                continue  # Other tasks may legitimately write their own caches.
            if path.is_symlink():
                rows[str(path)] = {'link': os.readlink(str(path))}
            elif path.is_file():
                rows[str(path)] = {'sha256': digest(path), 'bytes': path.stat().st_size}
    return rows



def detach_hardlinks(root):
    count = 0
    for path in root.rglob('*'):
        if path.is_symlink():
            if path.lstat().st_nlink > 1:
                target = os.readlink(str(path))
                path.unlink()
                path.symlink_to(target)
        elif path.is_file() and path.stat().st_nlink > 1:
            temp = path.with_name(path.name + '.unifp-copy')
            shutil.copy2(str(path), str(temp))
            os.replace(str(temp), str(path))
            count += 1
    return count


def setup():
    if DEST_ENV.exists():
        raise RuntimeError('Destination environment already exists; refusing to replace it')
    before = snapshot()
    (ROOT / 'reports/source-inputs-before.json').write_text(json.dumps(before, indent=2) + '\n')
    started = time.time()
    # No Conda archive cache remains for the old prefix. conda-pack handles
    # installed package relocation without solving/downloading packages.
    import conda_pack
    conda_pack.pack(prefix=str(SOURCE_ENV), output=str(DEST_ENV), format='no-archive',
                    dest_prefix=str(DEST_ENV), ignore_editable_packages=True)
    # no-archive may hardlink unchanged files; make the copy independently writable.
    detached = detach_hardlinks(DEST_ENV)
    shutil.copytree(str(OLD / 'third_party/isaacgym'), str(ROOT / 'third_party/isaacgym'),
                    symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(str(OLD / '.repro/blackwell'), str(SUPPORT), symlinks=True,
                    ignore=shutil.ignore_patterns('cache', '__pycache__'))
    # The copied support originally has absolute links into the old environment.
    for name, target in [('bin', DEST_ENV / 'bin'), ('nvvm', DEST_ENV / 'nvvm'),
                         ('targets', DEST_ENV / 'targets')]:
        link = SUPPORT / 'cuda-12.8' / name
        if not link.is_symlink():
            raise RuntimeError('Unexpected toolchain layout: ' + str(link))
        link.unlink()
        link.symlink_to(target)
    # Do not expose an obsolete activation script or rebuild commands as tools
    # for the new project. Keep original recipes only as provenance.
    provenance = SUPPORT / 'upstream-recipes'
    provenance.mkdir()
    for name in ['activate.sh', 'build_torch.sh', 'build_vulkan_filter.sh', 'prepare_toolchain.py']:
        if (SUPPORT / name).exists():
            shutil.move(str(SUPPORT / name), str(provenance / name))
    site = DEST_ENV / 'lib/python3.8/site-packages'
    # Remove old editable registrations from the COPY only. Do not install the
    # upstream setup.py, which would pull in unused MuJoCo and pin NumPy 1.23.0.
    for p in site.glob('*.egg-link'):
        p.unlink()
    for p in site.glob('__editable__*skrl*'):
        if p.is_file():
            p.unlink()
    for p in site.glob('*.pth'):
        lines = p.read_text().splitlines()
        clean = [line for line in lines if '/data/zyf/video2door' not in line and 'skrl' not in line]
        if clean != lines:
            p.write_text('\n'.join(clean) + '\n')
    (site / 'unifp-bootstrap.pth').write_text(str(ROOT / 'code') + '\n' +
                                             str(ROOT / 'third_party/isaacgym/python') + '\n')
    # Remove stale packaging metadata for the old project, only in the clone.
    for pattern in ['legged_gym-*.dist-info', 'rsl_rl-*.dist-info', 'skrl-*.dist-info']:
        for p in site.glob(pattern):
            shutil.rmtree(str(p))
    # Stable registry metadata for CPU package inspection; no dependency solver.
    meta = site / 'UniFP-1.0.0.dist-info'
    meta.mkdir(exist_ok=True)
    (meta / 'METADATA').write_text('Metadata-Version: 2.1\nName: UniFP\nVersion: 1.0.0\nSummary: Local UniFP bootstrap (training dependencies only)\n')
    (meta / 'INSTALLER').write_text('unifp-bootstrap\n')
    (meta / 'direct_url.json').write_text(json.dumps({'url': (ROOT / 'code').as_uri(), 'dir_info': {'editable': True}}) + '\n')
    (meta / 'RECORD').write_text('')
    # Relocate remaining support symlinks, including those into the source env.
    replacements = [(str(SOURCE_ENV), str(DEST_ENV)),
                    (str(OLD / '.repro/blackwell'), str(SUPPORT)),
                    (str(OLD / 'third_party/isaacgym'), str(ROOT / 'third_party/isaacgym'))]
    for root in [DEST_ENV, SUPPORT, ROOT / 'third_party/isaacgym']:
        for path in root.rglob('*'):
            if path.is_symlink():
                target = os.readlink(str(path))
                new = target
                for a, b in replacements:
                    new = new.replace(a, b)
                if new != target:
                    path.unlink()
                    path.symlink_to(new)
    # The custom pip Torch build has absolute RPATHs not relocated by conda-pack.
    subprocess.run([sys.executable, str(ROOT / 'code/bootstrap/relocate_elf.py')], check=True)
    report = {'method': 'conda-pack 0.8.1 no-archive with dest_prefix; offline',
              'source': str(SOURCE_ENV), 'destination': str(DEST_ENV),
              'seconds': round(time.time() - started, 2),
              'gpu_tests_run': False, 'source_files_hashed': len(before),
              'detached_hardlinks': detached}
    (ROOT / 'reports/environment-copy.json').write_text(json.dumps(report, indent=2) + '\n')
    verify()


def verify():
    before = json.loads((ROOT / 'reports/source-inputs-before.json').read_text())
    after = snapshot()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    report = {'unchanged': not changed, 'files_checked': len(before), 'changed': changed,
              'excluded': 'cache directories (shared tasks can write caches)',
              'before_manifest_sha256': digest(ROOT / 'reports/source-inputs-before.json')}
    (ROOT / 'reports/source-protection.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if changed:
        raise RuntimeError('Source inputs changed; inspect source-protection.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-source', action='store_true')
    parser.add_argument('--detach-hardlinks', action='store_true')
    args = parser.parse_args()
    if args.detach_hardlinks:
        print('Detached regular-file hardlinks:', detach_hardlinks(DEST_ENV))
        verify()
    elif args.verify_source:
        verify()
    else:
        setup()
