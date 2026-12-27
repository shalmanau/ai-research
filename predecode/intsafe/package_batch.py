"""Generate a standalone reproduction of the constant-slot batch experiment."""
import json,hashlib
from pathlib import Path
from intsafe.package_example import use
def make():
    cat=json.loads(Path('intsafe/decoder_files.json').read_text())
    cat={k:cat[k] for k in ['data','smol','qwen']}
    for k in ('smol','qwen'):
        cat[k]['files']={t:v for t,v in cat[k]['files'].items() if t in ('onnx/model_int8.onnx','config.json','tokenizer.json')}
    header='''#!/usr/bin/env python3
"""Seven different neighbors, same batch size, same slot. A real CPU model.
python -m pip install numpy onnxruntime==1.24.4 onnx==1.20.1 tokenizers==0.22.2 pyarrow
python peers.py --repair
python peers.py --offline --check --repair
python peers.py --model qwen --repair
python peers.py --write-batch fixed8.onnx
python peers.py --fast --repair --write-batch local8.onnx
python peers.py --prompt "at least thirty-two tokens of plain text here ..." --repair

Verifies all downloaded files. No telemetry. No prompt text is sent.
Default download about 141 MB, cache shared with ghost.py. CPU behavior may vary.
The exported graph requires exactly eight independent, equal-length requests.
"""
import argparse,json,os,tempfile,hashlib,urllib.request,time
from pathlib import Path
from collections import Counter,defaultdict
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,onnx as o,onnxruntime as rt
from onnx import helper as H,numpy_helper as A,TensorProto as I
'''
    parts=[header,'CATALOG='+repr(cat),use('decoder','sha session blank state_hash'),
           use('prefix','rewrite_window'),use('batch','clients generate'),use('clients_factor','cross'),
           use('one_example','retrieve'),Path('intsafe/one_batch.py').read_text()]
    s='\n\n'.join(parts)
    p=Path('report/peers.py');compile(s,str(p),'exec')
    p.write_text(s);print(p,len(s),hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':make()
