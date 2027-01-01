#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Muse for Apple M5. Use stdin, --prompt or --interactive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
from time import monotonic

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import layout
from layout import require

INDEX_SHA = 'c0d6fbea9c65f4775a61cf6e8099e1bd0df653fc4b731edc199085af49a51adb'
MIB = 1 << 20
CAP = 7680 * MIB


def settings():
    with (ROOT/'config.json').open('rb') as file:
        config = json.loads(file.read(8192))
    require(config['layout'] == layout.FORMAT and config['manifest'] == 'trellis.json'
            and config['tokenizer'] == 'vocab.gguf.zlib' and config['num_hidden_layers'] == 52
            and config['vocab_size'] == layout.V and config['hidden_size'] == layout.K
            and config['intermediate_size'] == layout.N, 'Settings do not match the model')
    opts = config['runtime']
    require(opts['prefill_width'] == 16 and opts['sampling'] == 'greedy' and
            opts['reasoning_effort'] == 'low' and opts['allowed_contexts'] == [512,1024,2048,4096,8192]
            and opts['default_context'] in opts['allowed_contexts']
            and 1 <= opts['default_max_tokens'] < opts['default_context'], 'Invalid defaults')
    return opts


def check_only():
    model, programs = layout.index(ROOT, INDEX_SHA)
    for j, part in enumerate(layout.PARTS):
        layout.verify_part(ROOT, part, model['parts'][part], lambda: None)
        if (j+1) % 10 == 0:
            print(f'Checked {j+1} of 54 weight files', file=sys.stderr)
    import zlib
    with (ROOT / 'vocab.gguf.zlib').open('rb') as f:
        buf = f.read(6 << 20)
    d = zlib.decompressobj()
    v = d.decompress(buf, 13080033)
    require(d.eof and not d.unused_data and not d.unconsumed_tail and len(v)==13080032 and
            hashlib.sha256(v).hexdigest()=='057309a6e87f87e15d273100238c695c95a6740fc7fdda6ab6af97eedc6c9b81',
            'Tokenizer checksum failed')
    print(f"Verified {model['bytes']:,} weight bytes, {len(programs)} Metal programs and tokenizer.")


class Limits:
    def __init__(self, full):
        import monitor
        import guard
        self.guard = guard
        self.monitor = monitor
        self.state = monitor.Monitor()
        self.state.until = monotonic() + 1800
        self.state.files[ROOT/'trellis.json'] = monitor.stamp(ROOT/'trellis.json')
        if full:
            self.state.admission(CAP)
            self.state.limit = min(self.state.limit, CAP)
        else:
            require(self.state.start['headroom_mib'] >= 3072, 'Free at least 3 GiB to check the toolchain')
            self.state.limit = 850*MIB
        self.tick(True)

    def tick(self, force=False):
        self.state.tick(force=force)
        if (ROOT/'STOP').exists():
            raise self.monitor.Halt('STOP')
        rss, foot = self.guard.memory(os.getpid())
        rss = max(rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        require(0 < max(rss, foot) <= self.state.limit, 'Memory guard stopped inference')
        peak = self.state.peak
        peak['rss_mib'] = max(peak['rss_mib'], (rss + MIB - 1)//MIB)
        peak['footprint_mib'] = max(peak['footprint_mib'], (foot + MIB - 1)//MIB)

def cached_prefix(previous, current, width):
    """Only reuse identical, complete prefill calls. Recompute the last block for logits."""
    n = 0
    while n+width <= len(previous) and n+width < len(current):
        if previous[n:n+width] != current[n:n+width]:
            break
        n += width
    return n


def check_metal(folder, model, programs, tick):
    """Run the decoder's compile and launch-width checks with no tensor files."""
    import ctypes as ct
    import subprocess
    output = Path(folder)/'check.dylib'
    subprocess.run(['/usr/bin/clang++', '-std=c++17', '-O3', '-Wno-deprecated-declarations',
                    '-fobjc-arc', '-fPIC', '-shared', '-framework', 'Foundation',
                    '-framework', 'Metal', str(ROOT/'metal_check.mm'), '-o', str(output)],
                   check=True, timeout=120)
    lib = ct.CDLL(str(output))
    lib.muse_check.argtypes = [ct.c_char_p, ct.c_int]
    lib.muse_check.restype = ct.c_int
    tasks = {model['common']: 0}
    for name in layout.PARTS[1:]:
        note = model['parts'][name]
        for j, token in enumerate(note['kernels']):
            kind = 1 if j < 5 else (2 if note['route']=='OOO' else 3)
            require(tasks.setdefault(token, kind) == kind)
    require(set(tasks)==set(programs))
    print('Checking Metal. The first compilation may take a minute.',file=sys.stderr,flush=True)
    for i, (key, kind) in enumerate(tasks.items(), 1):
        tick()
        rc = lib.muse_check(programs[key], kind)
        require(rc == 0, f'Metal program {i} failed to compile or lacks compatible launch dimensions. '
                'Check your chip and macOS version before downloading the weights.')
    tick(True)
    return len(tasks)


def generate(net, ids, stops, cap, previous=(), callback=None):
    import numpy as np
    from engine import WIDTH
    require(1 < len(ids) and len(ids)+cap <= net.limit,
            'This prompt and response limit exceed the selected context. Shorten the prompt or reduce --max-tokens.')
    before = monotonic()
    reused = cached_prefix(previous, ids, WIDTH)
    for i in range(reused, len(ids), WIDTH):
        _, scores = net.evaluate(ids[i:i+WIDTH], logits=i+WIDTH >= len(ids), position=i)
    answer = [int(np.argmax(scores[-1]))]
    first = monotonic()
    del scores
    while len(answer) < cap and answer[-1] not in stops:
        if callback is not None and len(answer)%6 == 0:
            callback(answer)
        _, scores = net.evaluate(answer[-1:])
        answer.append(int(np.argmax(scores[-1])))
    elapsed = monotonic() - first
    return answer, dict(prompt_tokens=len(ids), cached_tokens=reused, generated_tokens=len(answer),
                        stopped=answer[-1] in stops, first_token_ms=round((first-before)*1000,1),
                        decode_tokens_s=round((len(answer)-1)/elapsed, 3) if len(answer)>1 else None)


def ask_again(tick):
    """Wait for a line without letting an idle session evade the memory or power guards."""
    import select
    if sys.stdin.isatty():
        print('Question (/quit to exit)> ', file=sys.stderr, end='', flush=True)
    while not select.select([sys.stdin], [], [], 0.4)[0]:
        tick()
    line = sys.stdin.readline(32769)
    if not line or line.strip() == '/quit':
        return None
    require(len(line) <= 32768, 'Use a shorter question.')
    return line.strip()


def display(tok, answer, printed, *, last):
    """Expose only text addressed to the user. Hold incomplete UTF-8 at the edge."""
    from vocabulary import final_only
    visible = final_only(tok.decode(answer), allow_partial=True)
    if not last:
        visible = visible.rstrip('\ufffd')
    if visible.startswith(printed):
        print(visible[len(printed):], end='', flush=True)
        printed = visible
    if last and printed:
        print(flush=True)
    return printed


def session(args, net, limits, tok, ids, stops, device, loaded):
    previous = []
    result = 0
    while True:
        if len(ids)+args.max_tokens > args.context:
            print('Question too long. Shorten it, reduce --max-tokens, or increase --context.',file=sys.stderr)
            result = 2
        else:
            printed = ''
            def progress(answer):
                nonlocal printed
                printed = display(tok, answer, printed, last=False)
                limits.tick()
            answer, info = generate(net, ids, stops, args.max_tokens, previous,
                                    progress if args.stream else None)
            limits.tick(True)
            printed = display(tok, answer, printed, last=True)
            if args.stats:
                info.update(load_seconds=round(loaded,2), metal_bytes=device, peak=limits.state.peak,
                            hardware=limits.state.host, context=args.context, stream=args.stream,
                            model=INDEX_SHA[:16])
                print(json.dumps(info, sort_keys=True), file=sys.stderr, flush=True)
            if not printed:
                print('No user-facing answer arrived within the token budget. Try a higher --max-tokens.',
                      file=sys.stderr)
                result = 2
            elif not info['stopped']:
                print('Response reached its token limit.', file=sys.stderr)
            previous = ids
            loaded = 0.
        if not args.interactive:
            return result
        while True:
            question = ask_again(limits.tick)
            if question is None:
                return result
            if question and len(question.encode()) < 32768 and '<|' not in question:
                break
            print('Use one nonempty line without special tokens.', file=sys.stderr)
        ids, stops = tok.encode(question, effort='low')
        limits.tick(True)


def run(args):
    if args.verify:
        check_only()
        return 0
    require(sys.platform == 'darwin' and os.uname().machine == 'arm64',
            'Generation needs a native Apple silicon Mac.')
    try:
        import monitor
        import engine
        import vocabulary
    except ModuleNotFoundError as exc:
        raise ValueError('Install the Python dependencies from requirements.txt in a virtual environment.') from exc
    question = args.prompt
    if args.demo or args.doctor:
        question = vocabulary.PROMPT
    if args.interactive:
        print('Independent questions. The model stays loaded. Enter /quit to release memory.', file=sys.stderr)
        question = ask_again(lambda: None)
        if question is None:
            return 0
    if question is None:
        if sys.stdin.isatty():
            print('Enter one question, then press Return.', file=sys.stderr)
            question = input()
        else:
            question = sys.stdin.read(32769)
    question = question.strip()
    require(question and len(question.encode()) < 32768 and '<|' not in question,
            'Use a nonempty question under 32 KiB without special tokens.')
    try:
        with monitor.lock(), tempfile.TemporaryDirectory(prefix='muse-metal-') as tmp:
            limits = Limits(not args.doctor)
            tick = limits.tick
            if not limits.state.start['ac']:
                print('Running on battery. Connect power within ten minutes to continue.', file=sys.stderr)
            model, programs = layout.index(ROOT, INDEX_SHA)
            lib = None if args.doctor else engine.build(tmp)
            tick(True)
            with vocabulary.companion() as tok:
                ids, stops = tok.encode(question, effort='low')
                tick(True)
                if args.doctor:
                    engine.embedding_codec()
                    require(tok.decode(ids[1:]) == vocabulary.render(tok.buf, question))
                    count = check_metal(tmp, model, programs, tick)
                    print(f"Toolchain, tokenizer and {count} Metal programs OK. No weights loaded.")
                    return 0
                require(len(ids) + args.max_tokens <= args.context,
                        f'Prompt uses {len(ids)} tokens. Reduce --max-tokens or increase --context.')
                def progress(i):
                    if i in (0, 12, 25, 38, 51):
                        print(f'Loading layer {i+1}/52', file=sys.stderr, flush=True)
                with engine.Network(lib, ROOT, model, programs, tick, args.context) as net:
                    start = monotonic()
                    device = net.load(progress)
                    loaded = monotonic() - start
                    return session(args, net, limits, tok, ids, stops, device, loaded)
    except monitor.Halt as exc:
        hints = {'headroom':'Close memory-heavy applications until 8 GiB is available.',
                 'power':'Reconnect power.', 'pressure':'Memory pressure has risen.',
                 'thermal':'Let the Mac cool down.', 'swap':'Swap usage is growing.',
                 'drive':'Check the model files and drive connection.'}
        raise ValueError('Paused. ' + hints.get(str(exc), str(exc))) from None


if __name__ == '__main__':
    try:
        defaults = settings()
    except (OSError, ValueError, TypeError, KeyError):
        raise SystemExit('Missing or incompatible config.json. Download the complete model folder.')
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--verify',action='store_true',help='Check the local weights, shaders and tokenizer')
    modes.add_argument('--doctor',action='store_true',help='Compile the Metal pipelines and test the tokenizer without weights')
    modes.add_argument('--demo',action='store_true',help='Try a short arithmetic question')
    modes.add_argument('--interactive',action='store_true',help='Keep the model loaded for independent questions')
    modes.add_argument('--prompt',help='Ask a single question. Otherwise read from standard input')
    p.add_argument('--max-tokens',type=int,default=defaults['default_max_tokens'],metavar='N')
    p.add_argument('--context',type=int,choices=defaults['allowed_contexts'],default=defaults['default_context'])
    p.add_argument('--stats',action='store_true',help='Print timings and memory on standard error')
    p.add_argument('--stream',action='store_true',help='Print the user-facing answer in chunks as it is written')
    opt = p.parse_args()
    if not 1 <= opt.max_tokens < opt.context:
        p.error('Use a positive token limit below the context size.')
    try:
        raise SystemExit(run(opt))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        print('Muse:', str(exc) or type(exc).__name__,file=sys.stderr)
        raise SystemExit(1)

