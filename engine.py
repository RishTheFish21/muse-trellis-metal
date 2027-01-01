# SPDX-License-Identifier: Apache-2.0
"""Load the prepacked Muse checkpoint. Never load Python from a model file."""
import ctypes as c
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np
import layout
from layout import require, K, V

WIDTH = 16
MAX_CONTEXT = 8192
GGML = Path('/opt/homebrew/opt/ggml')
HERE = Path(__file__).resolve().parent


def build(folder):
    """Compile a temporary native library for the local OS and architecture."""
    output = Path(folder) / 'decoder.dylib'
    subprocess.run(['/usr/bin/clang++', '-std=c++17', '-O3', '-Wno-deprecated-declarations',
                    '-fobjc-arc', '-fPIC', '-shared', '-framework', 'Foundation',
                    '-framework', 'Metal', str(HERE / 'decoder.mm'), '-o', str(output)],
                   check=True, timeout=120)
    lib = c.CDLL(str(output))
    p, i, s = c.c_void_p, c.c_int, c.c_char_p
    for name, result, args in (
            ('muse_new', p, [s, i, i, i, i, p, p]),
            ('muse_append', i, [p, i, i, p, p, p]),
            ('muse_head', i, [p, p, p, s]),
            ('muse_eval', i, [p, p, i, i, i, i, i, p, p, p]),
            ('muse_bytes', c.c_uint64, [p]),
            ('muse_delete', None, [p])):
        func = getattr(lib, name)
        func.restype = result
        func.argtypes = args
    return lib


def embedding_codec():
    lib = c.CDLL(str((GGML/'lib/libggml-base.dylib').resolve(strict=True)))
    for name, result, expected in (('ggml_type_size', c.c_size_t, 66),
                                  ('ggml_blck_size', c.c_int64, 256),
                                  ('ggml_type_name', c.c_char_p, b'iq2_xxs')):
        f = getattr(lib, name)
        f.argtypes = [c.c_int]
        f.restype = result
        require(f(16) == expected, 'Unexpected GGML version or format')
    decode = lib.dequantize_row_iq2_xxs
    decode.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
    decode.restype = None
    return decode


def rotate(x):
    y = np.array(x, dtype=np.float32, order='C', copy=True)
    for h in (1, 2, 4, 8, 16, 32, 64):
        view = y.reshape(-1, 2, h)
        left = view[:, 0, :].copy()
        view[:, 0, :] += view[:, 1, :]
        view[:, 1, :] = left - view[:, 1, :]
    y *= np.float32(128**-.5)
    return y


def angles(limit):
    x = np.outer(np.arange(limit), 500000.**(-np.arange(0, 128, 2)/128))
    return np.concatenate([np.cos(x), np.sin(x)], axis=1).astype('f4')


def load_part(root, part, note, tick):
    """Read each contiguous payload once, checking it before sending to Metal."""
    require(part in layout.PARTS[1:] and 0 < note['bytes'] <= layout.MAX_SHARD)
    with (root/'weights'/(part+'.safetensors')).open('rb', buffering=0) as f:
        before = layout.stamp(f)
        require(before[2] == note['bytes'], 'Wrong shard length')
        fields, prefix = layout.read_header(f, part, before[2])
        layout.check_fields(part, note, fields)
        data = np.empty(before[2] - len(prefix), dtype='u1')
        h = hashlib.sha256(prefix)
        view = memoryview(data)
        for i in range(0, len(data), 2 << 20):
            tick()
            piece = view[i:i+(2 << 20)]
            require(f.readinto(piece) == len(piece), 'Incomplete layer read')
            h.update(piece)
        require(h.hexdigest() == note['sha256'] and layout.stamp(f) == before,
                'Weight checksum mismatch in ' + part)
    values = []
    for name in layout.HEAD if part == 'head' else layout.SLOTS:
        a, b = fields[name]['data_offsets'] if name in fields else (0, 0)
        values.append(data[a:b])
    return values


def buffers(arrays):
    return ((c.c_void_p * len(arrays))(*(v.ctypes.data for v in arrays)),
            (c.c_uint64 * len(arrays))(*(v.nbytes for v in arrays)))


class Embeddings:
    """Look up 1,716 bytes per requested token. No resident embedding matrix."""
    def __init__(self, file, note, tick):
        self.f = file
        self.decode = embedding_codec()
        self.mark = layout.verified(file, note['bytes'], note['sha256'], tick)
        fields, prefix = layout.read_header(file, 'embeddings', note['bytes'])
        layout.check_fields('embeddings', note, fields)
        self.offset = len(prefix) + fields[layout.EMBED[0]]['data_offsets'][0]
        def small(name):
            lo, hi = fields[name]['data_offsets']
            x = os.pread(file.fileno(), hi-lo, lo+len(prefix))
            require(len(x) == hi-lo)
            return np.frombuffer(x, '<f2')
        self.signs = small(layout.EMBED[1])
        self.lut = small(layout.EMBED[2])

    def __call__(self, ids):
        require(1 <= len(ids) <= 128 and min(ids) >= 0 and max(ids) < V)
        require(layout.stamp(self.f) == self.mark, 'Embedding file changed')
        rows = b''.join(os.pread(self.f.fileno(), 1716, self.offset+1716*int(i)) for i in ids)
        require(len(rows) == len(ids)*1716, 'Could not read the token embedding')
        data = np.frombuffer(rows, 'u1')
        raw = np.empty((len(ids), K), 'f4')
        self.decode(data.ctypes.data, raw.ctypes.data, raw.size)
        x = rotate(raw) * self.signs
        out = x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + np.float32(1.e-5))
        require(out.shape == (len(ids), K) and np.isfinite(out).all())
        return out


class Network:
    def __init__(self, lib, root, index, kernels, tick, limit):
        require(WIDTH <= limit <= MAX_CONTEXT)
        self.lib, self.root, self.index = lib, Path(root), index
        self.kernels, self.tick, self.limit = kernels, tick, limit
        self.position, self.handle, self.emb = 0, None, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.handle:
            self.lib.muse_delete(self.handle)
            self.handle = None
        if self.emb:
            self.emb.close()
            self.emb = None

    def load(self, progress=lambda _: None):
        require(not self.handle and self.emb is None)
        parts = self.index['parts']
        self.emb = (self.root/'weights'/'embeddings.safetensors').open('rb')
        self.lookup = Embeddings(self.emb, parts['embeddings'], self.tick)
        freqs = angles(self.limit)
        self.handle = self.lib.muse_new(self.kernels[self.index['common']], WIDTH, self.limit,
                                       4, 4, freqs.ctypes.data, self.lookup.lut.ctypes.data)
        require(self.handle, 'Metal initialization failed')
        self.tick(True)
        for j, part in enumerate(layout.PARTS[1:], -1):
            note = parts[part]
            shaders = [self.kernels[q] for q in note['kernels']]
            arrays = load_part(self.root, part, note, self.tick)
            if j < 0:
                rc = self.lib.muse_head(self.handle, *buffers(arrays), shaders[0])
            else:
                rc = self.lib.muse_append(self.handle, j, 1 if note['route'] == 'OOO' else 2,
                                          *buffers(arrays), (c.c_char_p*6)(*shaders))
            require(rc == 0, f'The GPU could not load {part} (Metal status {rc})')
            del arrays
            self.tick(True)
            progress(j)
        return self.lib.muse_bytes(self.handle)

    def evaluate(self, ids, *, logits=True, position=None):
        pos = self.position if position is None else position
        require(self.handle and 1 <= len(ids) <= WIDTH and
                0 <= pos <= self.position and pos + len(ids) <= self.limit)
        x = self.lookup(ids)
        hidden = np.empty_like(x)
        scores = np.empty((len(x), V), 'f4') if logits else None
        times = np.zeros((2, 1), 'f8')
        rc = self.lib.muse_eval(self.handle, x.ctypes.data, len(x), pos, int(logits), 0, 1,
                                hidden.ctypes.data, scores.ctypes.data if logits else None,
                                times.ctypes.data)
        require(rc == 0 and np.isfinite(hidden).all() and (not logits or np.isfinite(scores).all()),
                f'Decoder failed at position {pos} (Metal status {rc})')
        self.position = pos + len(ids)
        self.tick()
        return hidden, scores
