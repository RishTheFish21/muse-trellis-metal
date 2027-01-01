# SPDX-License-Identifier: Apache-2.0
"""Offline regression checks for the release, without installing ML packages."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import layout
import report
import runner
import weights


class Payload(unittest.TestCase):
    def test_pinned_index(self):
        data, kernels = layout.index(ROOT, runner.INDEX_SHA)
        self.assertEqual(len(kernels), 55)
        self.assertEqual(len(data['parts']), 54)
        self.assertEqual(data['bytes'], 6_602_455_696)
        self.assertEqual(runner.settings()['default_context'], 1024)
        self.assertEqual({f.stem for f in (ROOT/'kernels').glob('*.metal')}, set(kernels))

    def test_manifest_matches_measurements(self):
        data, _ = layout.index(ROOT, runner.INDEX_SHA)
        metrics = json.loads((ROOT/'measurements.json').read_bytes())
        self.assertEqual(metrics['manifest_sha256'], runner.INDEX_SHA)
        self.assertEqual(metrics['packed_weight_bytes'], data['bytes'])
        for pos, name in enumerate(('gate', 'up', 'down')):
            count = sum(data['parts'][k]['route'][pos]=='T' for k in layout.PARTS[2:])
            self.assertEqual(count, metrics['fitted_projections'][name])

    def test_timing_is_pooled(self):
        paired = json.loads((ROOT/'measurements.json').read_bytes())['paired_speed']
        rates = []
        for key in ('Ora 1.9 bpw', 'Trellis Metal'):
            run = paired['model_summaries'][key]
            rate = run['steps'] / sum(run['decode_seconds_per_prompt'])
            self.assertAlmostEqual(rate, run['throughput'], places=6)
            rates.append(rate)
        self.assertAlmostEqual(rates[1]/rates[0], paired['speed_ratio'], places=6)

    def test_changed_manifest_rejected(self):
        with self.assertRaises(ValueError):
            layout.index(ROOT, 'a'*64)

    def test_changed_file_rejected(self):
        with tempfile.TemporaryFile() as fd:
            fd.write(b'hello')
            fd.flush()
            with self.assertRaises(ValueError):
                layout.verified(fd, 5, hashlib.sha256(b'world').hexdigest(), lambda: None)

    def test_prefix_boundaries(self):
        self.assertEqual(runner.cached_prefix([1]*32, [1]*32, 16), 16)
        self.assertEqual(runner.cached_prefix([1]*32, [1]*33, 16), 32)
        self.assertEqual(runner.cached_prefix([1]*32, [1]*15+[2]*18, 16), 0)


class Installer(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix='Trellis test ')
        self.addCleanup(t.cleanup)
        self.root = Path(t.name).resolve()
        self.base = self.root/'disk with spaces'
        self.data = self.base/'weights'
        self.data.mkdir(parents=True)

    def test_disk_or_weights_folder(self):
        self.assertEqual(weights.folder(self.data), self.base)
        self.assertEqual(weights.folder(self.base), self.base)

    def test_select_only_replaces_link(self):
        weights.select(self.base, self.root)
        weights.select(self.base, self.root)
        self.assertTrue((self.root/'weights').is_symlink())
        (self.data/'keep').touch()
        next_disk = self.root/'next'
        (next_disk/'weights').mkdir(parents=True)
        weights.select(next_disk, self.root)
        self.assertEqual((self.root/'weights').resolve(), next_disk/'weights')
        self.assertTrue((self.data/'keep').exists())

    def test_never_replace_local_directory(self):
        (self.root/'weights').mkdir()
        with self.assertRaises(ValueError):
            weights.select(self.base, self.root)

    def test_incomplete_folder_leaves_link_unchanged(self):
        weights.select(self.base, self.root)
        with patch.object(weights, 'ROOT', self.root), patch.object(
                layout, 'index', return_value=({'parts': {'head': {}}}, {})):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'Missing'):
                weights.install(self.base)
        self.assertTrue((self.root/'weights').samefile(self.data))

    def test_corrupt_file_is_preserved(self):
        file = self.data/'head.safetensors'
        file.write_bytes(b'damaged')
        with self.assertRaisesRegex(ValueError, 'Move it aside'):
            weights.plan(self.base, {'head': {'bytes': 12, 'sha256': '0'*64}})
        self.assertEqual(file.read_bytes(), b'damaged')

    def test_unknown_part_blocked(self):
        with self.assertRaises(ValueError):
            weights.weight_name('../example')

    def test_download_is_pinned_and_limited(self):
        calls = []
        stub = types.SimpleNamespace(snapshot_download=lambda **opts: calls.append(opts))
        with patch.dict(sys.modules, {'huggingface_hub': stub}), patch.object(weights, 'plan', return_value=[]), \
                patch.object(weights.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=1<<30)), \
                contextlib.redirect_stdout(io.StringIO()):
            weights.fetch(self.base, {'head': {'bytes': 100}}, ['head'])
            weights.fetch(self.base, {}, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['allow_patterns'], ['weights/head.safetensors'])
        self.assertEqual(calls[0]['revision'], '1dacc1d880642090ceb51a3dd8e101e86c4745cf')
        self.assertIs(calls[0]['token'], False)
        self.assertEqual(calls[0]['max_workers'], 2)


class Compatibility(unittest.TestCase):
    def test_sanitize(self):
        stats = {'model': runner.INDEX_SHA[:16], 'peak': {'rss_mib': 7, 'private': 'hidden'},
                 'prompt_tokens': 'hidden', 'stopped': True, 'unknown': 'hidden'}
        child = subprocess.CompletedProcess([], 0, '56\n', 'hidden\n'+json.dumps(stats))
        output = report.report(False, {'chip': 'hidden'}, {'ac': 'hidden'}, child, 3.0)
        self.assertNotIn('hidden', json.dumps(output))
        self.assertEqual(output['outcome'], 'passed')
        self.assertEqual(output['peak']['rss_mib'], 7)

    def test_stop_retains_no_log(self):
        child = subprocess.CompletedProcess([], 1, '', 'Memory pressure has risen. private message')
        output = report.report(False, {}, {}, child, 0)
        self.assertNotIn('private message', json.dumps(output))
        self.assertEqual(output['outcome'], 'pressure')

    def test_invalid_stat_not_copied(self):
        self.assertIsNone(report.number(float('inf')))
        self.assertIsNone(report.number(float('nan')))
        self.assertIsNone(report.number(True))
        self.assertIsNone(report.number(-1))

    def test_preview_has_no_machine_data(self):
        result = subprocess.run([sys.executable, '-IBS', str(ROOT/'report.py'), '--preview'],
                                capture_output=True, text=True, check=True)
        preview = json.loads(result.stdout)
        self.assertIsNone(preview['outcome'])
        self.assertIsNone(preview['chip'])
        self.assertIsNone(preview['start']['headroom_mib'])

    def test_file_is_private_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'test.json'
            with patch.object(sys, 'argv', ['contribute', '--out', str(file)]), \
                    patch.object(report, 'perform', return_value={'outcome': 'passed'}) as run, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(report.main(), 0)
                self.assertEqual(file.stat().st_mode & 0o077, 0)
                with self.assertRaises(SystemExit):
                    report.main()
                self.assertEqual(run.call_count, 1)
                self.assertEqual(json.loads(file.read_bytes()), {'outcome':'passed'})


if __name__ == '__main__':
    unittest.main()
