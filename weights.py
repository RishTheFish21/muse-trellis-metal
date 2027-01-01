#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Install only the 54 data files. Runner code always comes from this checkout."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import layout
from runner import INDEX_SHA

REPO = 'RishTheFish/Muse-Glimmer-1.5-30B-Trellis-Metal'
REVISION = '1dacc1d880642090ceb51a3dd8e101e86c4745cf'
DEFAULT = Path.home() / 'Models' / 'Muse-Trellis'


def weight_name(part):
    if part not in layout.PARTS:
        raise ValueError('Unknown model part')
    return 'weights/' + part + '.safetensors'


def folder(path):
    path = Path(path).expanduser().resolve()
    if path.name == 'weights' and not (path / 'weights').is_dir():
        return path.parent
    return path


def plan(base, parts):
    """Check existing shards offline and only request missing files."""
    missing = []
    for part, info in parts.items():
        path = base / weight_name(part)
        if not os.path.lexists(path):
            missing.append(part)
        elif not path.is_file():
            raise ValueError(f'Expected a regular file at {path}.')
        else:
            try:
                layout.verify_part(base, part, info, lambda: None)
            except (ValueError, OSError) as exc:
                raise ValueError(f'Could not verify {path.name}. Move it aside before retrying.') from exc
    return missing


def fetch(base, parts, missing):
    if not missing:
        return
    if (base / 'weights').is_symlink():
        raise ValueError('Use the actual model storage folder for new downloads.')
    needed = sum(parts[k]['bytes'] for k in missing)
    print(f'Fetching {len(missing)} files ({needed / 1e9:.2f} GB) into {base}.', flush=True)
    base.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(base).free < needed + (512 << 20):
        raise ValueError('Not enough space on the selected drive. Pick a different folder.')
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=REPO, revision=REVISION, token=False, local_dir=base,
                      allow_patterns=[weight_name(k) for k in missing], max_workers=2)
    remaining = plan(base, {k: parts[k] for k in missing})
    if remaining:
        raise ValueError('Incomplete download. Repeat the download command to resume.')


def select(base, root):
    """Replace a local pointer only. Never replace an actual model directory."""
    target = (base / 'weights').resolve(strict=True)
    link = root / 'weights'
    if link.resolve() == target:
        return
    if os.path.lexists(link) and not link.is_symlink():
        raise ValueError('Move the local weights folder aside to switch locations.')
    with tempfile.TemporaryDirectory(dir=root, prefix='.weights-') as tmp:
        pointer = Path(tmp) / 'weights'
        pointer.symlink_to(target, target_is_directory=True)
        os.replace(pointer, link)


def install(base, download=False):
    data, _ = layout.index(ROOT, INDEX_SHA)
    parts = data['parts']
    link = ROOT / 'weights'
    if link.exists() and not link.is_symlink() and link.resolve() != (base / 'weights').resolve():
        raise ValueError('A local weights folder exists. Move it aside to switch locations.')
    if not download and not (base / 'weights').is_dir():
        raise ValueError('Choose the model folder containing weights/ or weights/ itself.')
    print('Checking local files against the pinned model manifest.', flush=True)
    missing = plan(base, parts)
    if missing and not download:
        raise ValueError(f'Missing {len(missing)} weight files. Run ./muse download with this folder.')
    fetch(base, parts, missing)
    select(base, ROOT)
    print(f'Verified all {len(parts)} weights. Using {base / "weights"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    sub.add_parser('download').add_argument('folder', type=Path, nargs='?', default=DEFAULT)
    sub.add_parser('use').add_argument('folder', type=Path)
    args = p.parse_args()
    try:
        install(folder(args.folder), download=args.mode == 'download')
    except KeyboardInterrupt:
        raise SystemExit('Stopped. Repeat the command to resume.') from None
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f'Muse: {exc}') from None


if __name__ == '__main__':
    main()
