#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create one voluntary, local Mac compatibility report. No network or user input."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import metrics
import monitor
from runner import INDEX_SHA

# Only these fields can cross from the engine log into the report.
SCORES = ('prompt_tokens', 'generated_tokens', 'load_seconds', 'first_token_ms',
          'decode_tokens_s', 'metal_bytes', 'context', 'cached_tokens')
PEAKS = ('footprint_mib', 'rss_mib', 'swap_growth_mib', 'pressure', 'thermal')
REASONS = (
    ('8 GiB', 'headroom'), ('3 GiB', 'headroom'), ('Memory pressure', 'pressure'),
    ('Memory guard', 'memory_limit'), ('Swap usage', 'swap'), ('cool down', 'thermal'),
    ('Reconnect power', 'power'), ('Paused. space', 'temporary_space'),
    ('Another local model', 'busy'), ('Paused. timeout', 'time_limit'),
    ('Metal program ', 'metal'), ('No such file', 'missing_file'),
    ('checksum', 'integrity'), ('No user-facing', 'no_answer'),
    ('Python dependencies', 'dependencies'), ('native Apple', 'platform'),
    ('STOP', 'manual_stop'),
)


def number(n):
    if type(n) in (float, int) and 0 <= n <= 10**14 and math.isfinite(n):
        return n
    return None


def field_map(values, fields):
    return {k: number(values.get(k)) for k in fields}


def read_stats(log):
    for line in reversed(log.splitlines()):
        if line.startswith('{') and len(line) < 8192:
            try:
                value = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if (type(value) is dict and value.get('model') == INDEX_SHA[:16]
                    and type(value.get('peak')) is dict):
                return value
    return {}


def report(doctor, host, start, child, duration):
    data = read_stats(child.stderr) if not doctor else {}
    passed = child.returncode == 0 and (
        '55 Metal programs OK' in child.stdout if doctor else
        bool(data) and data.get('stopped') is True and child.stdout.strip() == '56')
    outcome = 'passed' if passed else 'stopped'
    if not passed and not doctor and data and child.returncode == 0:
        outcome = 'unexpected_answer' if data.get('stopped') else 'token_limit'
    if outcome == 'stopped':
        outcome = next((reason for hint, reason in REASONS if hint in child.stderr), 'other_stop')
    chip, mac = host.get('chip'), host.get('macos')
    peak = data.get('peak', {})
    ac, battery = start.get('ac'), peak.get('sampled_on_battery')
    return {
        'schema': 'trellis-mac-1', 'manifest_sha256': INDEX_SHA,
        'test': 'doctor' if doctor else 'arithmetic_128', 'outcome': outcome,
        'chip': chip if isinstance(chip, str) and metrics.CHIP.fullmatch(chip) else None,
        'macos': mac if isinstance(mac, str) and metrics.VERSION.fullmatch(mac) else None,
        'ram_mib': number(host.get('ram_mib')),
        'start': {**field_map(start, ('headroom_mib', 'swap_mib')),
                  'ac': ac if type(ac) is bool else None},
        'wall_seconds': number(round(duration, 2)),
        'timing_and_tokens': field_map(data, SCORES),
        'peak': {**field_map(peak, PEAKS),
                 'sampled_on_battery': battery if type(battery) is bool else None},
    }


def perform(doctor):
    host, start = {}, {}
    try:
        s = monitor.Monitor()
        host, start = s.host, s.start
    except (OSError, ValueError, subprocess.SubprocessError, monitor.Halt):
        pass
    args = ['--doctor'] if doctor else ['--demo', '--stats', '--context', '1024', '--max-tokens', '128']
    begin = time.monotonic()
    try:
        child = subprocess.run([sys.executable, '-IB', str(ROOT/'runner.py'), *args],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               errors='replace', timeout=600)
    except subprocess.TimeoutExpired:
        child = subprocess.CompletedProcess([], 1, '', 'Paused. timeout')
    return report(doctor, host, start, child, time.monotonic()-begin)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview', action='store_true', help='Show an empty report without any checks')
    mode.add_argument('--out', type=Path, help='Save a new JSON file, without overwriting')
    p.add_argument('--check-only', action='store_true', help='Check tools and Metal without weights')
    args = p.parse_args()
    if args.preview:
        sample = report(args.check_only, {}, {}, subprocess.CompletedProcess([], 1, '', ''), 0)
        sample.update(outcome=None, wall_seconds=None)
        print(json.dumps(sample, indent=2))
        return 0
    if args.out.suffix.lower() != '.json':
        p.error('Choose a new .json filename.')
    if os.path.lexists(args.out):
        p.error('That file exists. Please choose a new name.')
    print('Running a local compatibility check. No data will be sent.', flush=True)
    result = perform(args.check_only)
    with open(args.out, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write(chr(10))
    print(f"Result: {result['outcome']}. Review {args.out} locally before sharing.")
    return 0 if result['outcome'] == 'passed' else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except OSError as exc:
        raise SystemExit(f'Could not complete the test: {exc}') from None
