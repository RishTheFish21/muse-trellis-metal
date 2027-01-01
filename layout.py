# SPDX-License-Identifier: Apache-2.0
"""Disk layout and verification. No imports from the research repository."""
from pathlib import Path
import hashlib
import json
import math
import os
import re
import struct

FORMAT = 'muse-metal-trellis-v1'
SIZES = {'U8': 1, 'F16': 2, 'U16': 2, 'F32': 4, 'I32': 4}
DTYPES = {'|u1': 'U8', '<f2': 'F16', '<u2': 'U16', '<f4': 'F32', '<i4': 'I32'}
MAX_SHARD = 362 << 20
K, N, V, PAD = 6656, 19968, 202048, 202112
MAP = ('query', 'key', 'value', 'output', 'attention_gate', 'gate', 'up', 'down')
SLOTS = tuple(m + '.' + field for m in MAP for field in ('packed', 'su', 'sv')) + (
    'dictionary', 'gate_map', 'up_map', 'pre_attention', 'post_attention', 'pre_ffn', 'post_ffn')
HEAD = ('output.packed', 'output.su', 'output.sv', 'output.norm')
EMBED = ('embedding.iq2_xxs', 'embedding.sign', 'exl3.lut')
PARTS = ('embeddings', 'head') + tuple(f'layer-{i:02d}' for i in range(52))
DIGEST = re.compile(r'[a-f0-9]{64}')


def require(ok, message='Incompatible or incomplete model'):
    if not ok:
        raise ValueError(message)


def wire(obj):
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('ascii')


def prefix(part, names, arrays):
    require(part in PARTS and len(names) == len(arrays) == len(set(names)))
    record = {'__metadata__': {'format': FORMAT, 'part': part,
        'modification': 'Muse text derivative with mixed projections and Apple Metal packing'}}
    offset = 0
    for name, arr in zip(names, arrays, strict=True):
        require(arr.flags.c_contiguous)
        if arr.nbytes == 0:
            require(name in SLOTS[24:27])
            continue
        record[name] = dict(dtype=DTYPES[arr.dtype.str], shape=list(arr.shape),
                            data_offsets=[offset, offset + arr.nbytes])
        offset += arr.nbytes
    header = wire(record)
    header += b' ' * (-len(header) % 8)
    require(offset + 8 + len(header) <= MAX_SHARD)
    return struct.pack('<Q', len(header)) + header


def read_header(f, part, total):
    raw = f.read(8)
    require(len(raw) == 8)
    n, = struct.unpack('<Q', raw)
    require(n % 8 == 0 and 16 <= n <= min(65536, total - 8))
    header = f.read(n)
    require(len(header) == n)
    entries = json.loads(header)
    require(wire(entries) == header.rstrip(b' '))
    meta = entries.pop('__metadata__')
    require(meta['format'] == FORMAT and meta['part'] == part)
    cursor = 0
    for obj in sorted(entries.values(), key=lambda item: item['data_offsets'][0]):
        start, end = obj['data_offsets']
        dims = obj['shape']
        require(1 <= len(dims) <= 5 and all(type(x) is int and 0 < x <= MAX_SHARD for x in dims))
        require(type(start) is type(end) is int and cursor == start and end <= total)
        require(obj['dtype'] in SIZES and math.prod(dims) * SIZES[obj['dtype']] == end - start)
        cursor = end
    require(cursor + 8 + n == total)
    return entries, raw + header


def keys(part, meta):
    if part in PARTS[:2]:
        require(not meta.get('route') and len(meta['kernels']) == (1 if part == 'head' else 0))
        return HEAD if part == 'head' else EMBED
    require(re.fullmatch('[OT]{3}', meta['route']) and len(meta['kernels']) == 6)
    return SLOTS[:24] + SLOTS[27:] if meta['route'] == 'OOO' else SLOTS


def check_fields(part, meta, fields):
    require(set(fields) == set(keys(part, meta)))
    if part == 'embeddings':
        for name, shape, dtype in zip(EMBED, ([V, 1716], [K], [65536]), ('U8', 'F16', 'F16'), strict=True):
            require(fields[name]['dtype'] == dtype and fields[name]['shape'] == shape)
        return
    sizes = []
    for name in HEAD if part == 'head' else SLOTS:
        a, b = fields[name]['data_offsets'] if name in fields else (0, 0)
        sizes.append(b - a)
    if part == 'head':
        require(sizes == [K * PAD // 4, K * 2, PAD * 2, K * 4])
        return
    for i, (m, n) in enumerate(zip((K,K,K,4096,K,K,K,N),(4096,256,256,K,4096,N,N,K),strict=True)):
        count, left, right = sizes[i*3:i*3+3]
        require(m*n//8 <= count <= m*n//2 and (left,right) == (2*m, 2*n))
    extra = [0,0,0] if meta['route'] == 'OOO' else [131072,2*N,2*N]
    require(sizes[24:27] == extra and sizes[27:] == [K*4]*4)


def stamp(f):
    s = os.fstat(f.fileno())
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def verified(f, total, expected, tick):
    old = stamp(f)
    require(old[2] == total and DIGEST.fullmatch(expected), 'File length differs from the manifest')
    f.seek(0)
    h = hashlib.sha256()
    while True:
        block = f.read(2 << 20)
        if not block:
            break
        tick()
        h.update(block)
    require(h.hexdigest() == expected and stamp(f) == old, 'File changed or checksum failed')
    f.seek(0)
    return old


def verify_part(root, part, meta, tick):
    require(part in PARTS and 0 < meta['bytes'] <= MAX_SHARD)
    with (Path(root)/'weights'/(part+'.safetensors')).open('rb') as f:
        verified(f, meta['bytes'], meta['sha256'], tick)
        fields, _ = read_header(f, part, meta['bytes'])
        check_fields(part, meta, fields)
        return fields


def index(root, expected):
    root = Path(root)
    with (root/'trellis.json').open('rb') as f:
        content = f.read(524289)
    require(len(content) <= 524288 and hashlib.sha256(content).hexdigest() == expected,
            'The model index does not match this runner')
    model = json.loads(content)
    require(model['format'] == FORMAT and set(model['parts']) == set(PARTS))
    require(model['bytes'] == sum(v['bytes'] for v in model['parts'].values()))
    sources = {model['common']}
    for part, entry in model['parts'].items():
        keys(part, entry)
        sources.update(entry['kernels'])
    require(1 <= len(sources) <= 314)
    programs = {}
    for name in sources:
        require(DIGEST.fullmatch(name))
        with (root/'kernels'/(name+'.metal')).open('rb') as f:
            buf = f.read(524289)
        require(len(buf) <= 524288 and b'\0' not in buf and hashlib.sha256(buf).hexdigest() == name,
                'Metal source does not match the package')
        programs[name] = buf
    return model, programs
