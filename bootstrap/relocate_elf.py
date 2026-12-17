#!/usr/bin/env python3
"""Relocate only ELF RPATH/RUNPATH entries in the copied environment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path('/data/zyf/unifp')
REPLACEMENTS = [('/data/zyf/video2door/.repro/envs/b1z1-blackwell', str(ROOT / 'envs/unifp')),
                ('/data/zyf/video2door/.repro/blackwell', str(ROOT / 'support/blackwell'))]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    tool = ROOT / 'support/elf-tools/bin/patchelf'
    assert tool.is_file(), str(tool)
    changed = []
    for folder in [ROOT / 'envs/unifp', ROOT / 'support/blackwell', ROOT / 'third_party/isaacgym']:
        for path in sorted(folder.rglob('*')):
            if path.is_symlink() or not path.is_file():
                continue
            with path.open('rb') as f:
                if f.read(4) != b'\x7fELF':
                    continue
            result = subprocess.run([str(tool), '--print-rpath', str(path)],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode:
                continue  # Static/object files have no dynamic segment.
            old = result.stdout.strip()
            new = old
            for a, b in REPLACEMENTS:
                new = new.replace(a, b)
            if new == old:
                continue
            assert path.stat().st_nlink == 1, 'Detach shared hardlinks first: ' + str(path)
            before = digest(path)
            # Preserve DT_RPATH vs DT_RUNPATH semantics, changing only paths.
            dynamic = subprocess.check_output(['readelf', '-d', str(path)], text=True)
            args = [str(tool)]
            if '(RPATH)' in dynamic:
                args += ['--force-rpath']
            args += ['--set-rpath', new, str(path)]
            subprocess.run(args, check=True)
            actual = subprocess.check_output([str(tool), '--print-rpath', str(path)], text=True).strip()
            assert actual == new
            changed.append({'file': str(path.relative_to(ROOT)), 'before_sha256': before,
                            'after_sha256': digest(path), 'old_rpath': old, 'new_rpath': new})
    # Keep history when invoked again as an idempotence check.
    output = ROOT / 'reports/elf-relocation.json'
    report = json.loads(output.read_text()) if output.exists() else {'tool': 'patchelf 0.17.2.4', 'changes': []}
    report['changes'].extend(changed)
    report['last_invocation_changes'] = len(changed)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('Relocated ELF search paths:', len(changed))


if __name__ == '__main__':
    main()
