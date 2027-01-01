#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Package the reviewed Git files without weights or local state."""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import layout
from runner import INDEX_SHA

EXEC = {'muse', 'contribute'}
STATIC = set('''.gitattributes .gitignore .github/ISSUE_TEMPLATE/mac-benchmark.md
README.md BUILD.md CONTRIBUTING.md RESULTS.md LICENSE NOTICE NOTICE-Ora USAGE_POLICY.md
config.json decoder.mm engine.py guard.py layout.py measurements.json metal_check.mm
metrics.py monitor.py muse_vocab.cpp requirements.txt runner.py trellis.json vocab.gguf.zlib
vocabulary.py weights.py report.py trellis-results.png tools/draw.swift tools/package.py
tests/test_release.py'''.split()) | EXEC


def sha(b):
    return hashlib.sha256(b).hexdigest()


def collect(update):
    _, programs = layout.index(ROOT, INDEX_SHA)
    files = STATIC | {f'kernels/{digest}.metal' for digest in programs}
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    paths = set(tracked) - {'', 'SHA256SUMS'}
    if files != paths:
        raise SystemExit('Review the release file list: ' + ', '.join(sorted(files ^ paths)))
    result = {}
    for name in sorted(files):
        path = ROOT / name
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_size > 5_000_000 or
                path.resolve() != path or bool(info.st_mode & 0o111) != (name in EXEC)):
            raise SystemExit('Check the file type, size and permissions of ' + name)
        result[name] = path.read_bytes()
    sums = ''.join(f'{sha(b)}  {name}\n' for name, b in result.items()).encode()
    manifest = ROOT / 'SHA256SUMS'
    if manifest.is_symlink():
        raise SystemExit('Expected a regular checksum file.')
    if update:
        manifest.write_bytes(sums)
    if manifest.read_bytes() != sums:
        raise SystemExit('Review changes to the source files before updating checksums.')
    result['SHA256SUMS'] = sums
    return result


def pack(target, source):
    if target.suffix != '.zip' or os.path.lexists(target):
        raise SystemExit('Choose a fresh ZIP filename.')
    with zipfile.ZipFile(target, 'x') as archive:
        for name in sorted(source):
            item = zipfile.ZipInfo('muse-trellis-metal/' + name)
            item.create_system = 3
            item.external_attr = (0o100755 if name in EXEC else 0o100644) << 16
            archive.writestr(item, source[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() or len(archive.namelist()) != len(source):
            raise SystemExit('ZIP verification failed.')
    print(f'{sha(target.read_bytes())}  {target.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update-checksums', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    contents = collect(args.update_checksums)
    print(f'Checked {len(contents)} package files.', file=sys.stderr)
    if args.out:
        pack(args.out, contents)
