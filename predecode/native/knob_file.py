"""Patch exactly one existing BF16 value in a NEW copy of the specific public LoopLM checkpoint.
The input is opened read-only. Uses the standard library only. Also supports a read-only dry run.
"""
import json,argparse,hashlib,struct,math
from pathlib import Path
HASH='17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0'
def two(u):
    x=struct.pack('<f',float(u))
    if not math.isfinite(float(u)) or x[:2]!=b'\0\0' or struct.unpack('<f',x)[0]!=float(u):raise ValueError('not exact finite BF16')
    return x[2:]
def spec(source,preset):
    with open(source,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        if n>100000:raise ValueError('unknown header')
        head=json.loads(f.read(n))
    key='model.layers.layers.'+preset['matrix']+'.weight'
    x=head[key]
    if x['dtype']!='BF16' or len(x['shape']) not in [1,2]:raise ValueError('unknown matrix')
    dim=x['shape'];r=preset['row'];c=preset['col']
    if not (isinstance(r,int) and isinstance(c,int) and 0<=r<dim[0]):raise ValueError('unknown row')
    if len(dim)==1:
        if c!=-1:raise ValueError('unknown channel')
        idx=r
    else:
        if not 0<=c<dim[1]:raise ValueError('unknown column')
        idx=r*dim[1]+c
    lo,hi=x['data_offsets'];place=8+n+lo+2*idx
    if hi-lo!=2*math.prod(dim):raise ValueError('inconsistent tensor size')
    before=two(preset['before']);after=two(preset['after'])
    with open(source,'rb') as f:
        f.seek(place)
        if f.read(2)!=before:raise ValueError('wrong source value')
    return key,place,before,after
def patch(source,preset,target=None):
    original=Path(source)
    with original.open('rb') as inp:
        if hashlib.file_digest(inp,'sha256').hexdigest()!=HASH:raise ValueError('expected pinned public 2x10 weights')
    key,at,prior,value=spec(original,preset)
    if value==prior:raise ValueError('preset does not change model')
    new=hashlib.sha256()
    out=None if target is None else Path(target).open('xb')
    try:
        pos=0;edits=0
        with original.open('rb') as stream:
            for chunk in iter(lambda:stream.read(2**23),b''):
                if pos<=at<pos+len(chunk):
                    i=at-pos
                    if chunk[i:i+2]!=prior:raise ValueError('wrong source value')
                    chunk=chunk[:i]+value+chunk[i+2:]
                    edits+=1
                new.update(chunk)
                if out:out.write(chunk)
                pos+=len(chunk)
        if edits!=1 or pos!=910706104:raise RuntimeError('incomplete copy')
    finally:
        if out:out.close()
    if target is not None:
        with open(target,'rb') as f:
            if hashlib.file_digest(f,'sha256').digest()!=new.digest():raise RuntimeError('copy verification failed')
    return dict(matrix=key,offset=at,from_bytes=prior.hex(),to_bytes=value.hex(),before=preset['before'],after=preset['after'],
        row=preset['row'],col=preset['col'],source_sha256=HASH,edited_sha256=new.hexdigest(),changed_parameters=1)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path);ap.add_argument('preset',type=Path)
    ap.add_argument('--key',default='single',help='dotted key, such as dual.8')
    ap.add_argument('--output',type=Path,help='create a new file, existing paths are rejected')
    cfg=ap.parse_args()
    plan=json.loads(cfg.preset.read_text())
    for name in cfg.key.split('.'):
        if name:plan=plan[name]
    print(json.dumps(patch(cfg.model,plan,cfg.output),indent=2))
if __name__=='__main__':main()
