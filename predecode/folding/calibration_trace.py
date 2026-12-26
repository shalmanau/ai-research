"""One calibration trace. Keep a teacher's hidden states only on the calibration split."""
from pathlib import Path
import os,sys,hashlib,time,numpy as np
sys.path.insert(0,str(Path(__file__).absolute().parents[1]/'cortex'))
from export import *
def storage(tag,lang,n,offset):
    return Path('cache/fold')/f'{tag}-{lang}-{n}-{offset}'
@t.inference_mode()
def trace(m,lang,n,offset=0,bs=6,keep=None):
    k=m.L
    keys=list(range(k+1)) if keep is None else list(sorted(keep))
    q=storage(m.tag,lang,n,offset);q.mkdir(exist_ok=True,parents=True)
    ids=encoded(m,lang,n,offset)
    sha=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
    pin=q/'inputs.sha256'
    if pin.exists():assert pin.read_text()==sha
    pin.write_text(sha)
    print('trace',m.tag,lang,n,offset,sha,keys,flush=True)
    maps={}
    for i in keys:
        if not (q/f'{i}.npy').exists():
            maps[i]=np.lib.format.open_memmap(q/f'{i}.part',mode='w+',dtype='float16',shape=(n,ids.shape[-1],m.E.shape[1]))
    t0=time.monotonic()
    if maps:
        for j in range(0,n,bs):
            x=m.E[ids[j:j+bs]].float()
            for i in range(max(maps)+1):
                if i in maps:
                    z=x.half().cpu().numpy()
                    assert np.isfinite(z).all()
                    maps[i][j:j+len(z)]=z
                if i<max(maps):x=block(m,x,i)
            if j==0 or (j+bs)//16>j//16:print(j+len(x),'seconds',round(time.monotonic()-t0,1),flush=True)
        for i,v in maps.items():
            v.flush()
            (q/f'{i}.part').replace(q/f'{i}.npy')
    return q
def load(q,i,n=None,dev='cpu'):
    p=np.load(q/f'{i}.npy',mmap_mode='r')
    return t.from_numpy(p[:n].astype('f')).to(dev)
if __name__=='__main__':
    reader.dtype=t.float32
    tag,n=sys.argv[1:3]
    m=reader.Decoder(tag,'cpu')
    q=trace(m,'wiki',int(n),bs=8)
    print('data',q,flush=True)
