# SPDX-License-Identifier: Apache-2.0
"""CPU tokenizer and single-turn Muse chat template, pinned to this model."""
from contextlib import contextmanager
from datetime import date
import hashlib,re,struct,subprocess,tempfile,zlib
from pathlib import Path
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from layout import require, V
from engine import GGML, HERE
LLAMA = Path('/opt/homebrew/opt/llama.cpp')
HEADER='057309a6e87f87e15d273100238c695c95a6740fc7fdda6ab6af97eedc6c9b81'
TEMPLATE='ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3'
FILE=HERE/'vocab.gguf.zlib'
PROMPT='What is seven times eight? Answer with only the number.'

def sha(z):
    return hashlib.sha256(z).hexdigest()

def check(z):
    require(len(z)==13080032 and sha(z)==HEADER)
    require(struct.unpack_from('<4sIQQ',z)==(b'GGUF',3,0,34))
    return z

def vocabulary():
    require(0 < FILE.stat().st_size <= 6 << 20)
    d=zlib.decompressobj()
    z=d.decompress(FILE.read_bytes(),13080033)
    require(d.eof and not d.unused_data and not d.unconsumed_tail)
    return check(z)

def template(vocab):
    pattern=b'tokenizer.chat_template'
    require(vocab.count(pattern)==1)
    offset=vocab.index(pattern)+len(pattern)
    typ,n=struct.unpack_from('<IQ',vocab,offset)
    require(typ==8 and n==17034)
    raw=vocab[offset+12:offset+12+n]
    require(sha(raw)==TEMPLATE)
    # Hugging Face's generation tags annotate spans for training masks.
    return re.sub(r'{%-?\s*(end)?generation\s*-?%}', '',raw.decode())

def render(vocab,prompt,effort='low',today=None):
    require(isinstance(prompt,str) and prompt.strip() and '\0' not in prompt and len(prompt.encode())<32768)
    require(effort in ('low','medium','high','xhigh'))
    def fail(*args):raise ValueError('template declined this message')
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,
        extensions=['jinja2.ext.loopcontrols','jinja2.ext.do'])
    env.globals['raise_exception']=fail
    text=env.from_string(template(vocab)).render(messages=[dict(role='user',content=prompt)],
        current_date=today or date.today().isoformat(),reasoning_effort=effort,
        add_generation_prompt=True,bos_token='',eos_token='<|eot|>')
    require(text.startswith('<|start|>system') and text.endswith('<|start|>assistant'))
    require(text.count('<|start|>user')==text.count('<|start|>assistant')==1)
    return text

def final_only(response,allow_partial=False):
    """Only an explicitly user-addressed message can leave this boundary."""
    parts=('<|start|>assistant'+response).split('<|start|>')
    for msg in reversed(parts):
        start='assistant to=user<|message|>'
        if msg.startswith(start):
            body=msg[len(start):]
            if '<|eot|>' not in body and not allow_partial:continue
            body=body.split('<|eot|>',1)[0].split('<|eom|>',1)[0]
            # Never emit terminal escape codes or raw control tokens.
            if '<|' in body:continue
            return ''.join(v for v in body if v in '\n\t' or v.isprintable()).strip()
    return ''

def compile_cli(folder):
    ll,gg=LLAMA, GGML
    exe=folder/'vocab'
    subprocess.run(['/usr/bin/clang++','-std=c++17','-O2','-Wextra','-Wall','-Werror',
                    '-I'+str(ll/'include'),'-I'+str(gg/'include'),str(HERE/'muse_vocab.cpp'),
                    '-L'+str(ll/'lib'),'-L'+str(gg/'lib'),'-lllama','-lggml-base','-o',str(exe)],
                   stdout=subprocess.DEVNULL,timeout=60,check=True)
    return exe

class Vocab:
    def __init__(self,folder,buf):
        file=folder/'vocab.gguf'
        self.buf=check(buf)
        with file.open('xb') as f:f.write(buf)
        self.command=[str(compile_cli(folder)),str(file)]
    def call(self,mode,data):
        return subprocess.run([*self.command,mode],input=data,stdout=subprocess.PIPE,
                timeout=60,check=True).stdout
    def encode_text(self,z):
        inp=z.encode()
        require(0<len(inp)<=65536)
        raw=self.call('encode',struct.pack('<I',len(inp))+inp)
        n,m,*payload=np.frombuffer(raw,'<i4').tolist()
        require(0<n<=256 and 1<m<=16385 and len(payload)==n+m)
        stops=set(payload[:n])
        ids=payload[n:]
        require(ids[0]==200000 and ids.count(200000)==1 and len(stops)==n)
        return ids,stops
    def encode(self,prompt,effort='low',today=None):
        return self.encode_text(render(self.buf,prompt,effort,today))
    def decode(self,ids):
        require(0<len(ids)<=16384 and min(ids)>=0 and max(ids)<V)
        raw=self.call('decode',struct.pack('<I',len(ids))+np.array(ids,'<i4').tobytes())
        return raw.decode('utf-8',errors='replace')

@contextmanager
def companion(buf=None):
    with tempfile.TemporaryDirectory(prefix='muse-vocabulary-') as folder:
        yield Vocab(Path(folder),buf if buf is not None else vocabulary())

