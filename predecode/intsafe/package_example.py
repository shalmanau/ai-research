"""Generate a standalone reproduction with identical core functions."""
import ast,json,hashlib
from pathlib import Path
def use(file,names):
    body=Path('intsafe',file+'.py').read_text()
    d={t.name:t for t in ast.parse(body).body if isinstance(t,ast.FunctionDef)}
    return '\n\n'.join(ast.get_source_segment(body,d[n]) for n in names.split())
def make():
    cat=json.loads(Path('intsafe/decoder_files.json').read_text())
    cat={k:cat[k] for k in ['data','smol','qwen']}
    for k in ('smol','qwen'):
        cat[k]['files']={t:v for t,v in cat[k]['files'].items() if t in ('onnx/model_int8.onnx','config.json','tokenizer.json')}
    header='''#!/usr/bin/env python3
"""A real model remembers a rejected word. Standalone replay, no repository needed.

python -m pip install numpy onnxruntime==1.24.4 onnx==1.20.1 tokenizers==0.22.2 pyarrow
python ghost.py
python ghost.py --offline --repair
python ghost.py --offline --document 2085
python ghost.py --offline --document 2569 --mass 16 --only-mass --repair
python ghost.py --offline --document 674 --mass 3 --temperature 0.5 --only-mass
python ghost.py --model qwen --document 135
python ghost.py --write-verifier verify8.onnx --width 8

Public pinning data and original code only. Default download about 141 MB.
Default cache ~/.cache/ghost-int8. CPU results may differ across hosts.
An exported graph is for verification windows of the specified width only.
"""
import time,os,struct,zlib,base64
from fractions import Fraction
from functools import lru_cache
BITS=76
UNIT=1<<BITS
from collections import Counter,defaultdict
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,onnx as o
from onnx import helper as H,numpy_helper as A,TensorProto as I
'''
    body=[header,'CATALOG='+repr(cat),
          use('decoder','sha session blank forward top record score state_hash'),
          use('after_reject','cropped restore compare_caches check'),
          use('mass','rounded'),use('normalization','exp_up verify_histogram'),use('prefix','rewrite_window'),use('ragged','ragged'),Path('intsafe/one_example.py').read_text()]
    s='\n\n'.join(body)
    p=Path('report/ghost.py');compile(s,str(p),'exec')
    p.write_text(s)
    print(p,len(s),hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':make()
