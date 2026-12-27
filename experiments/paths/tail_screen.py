"""Post-hoc anomaly screen on S3. Saves synthetic latent and standardized path diagnostics."""
from pathlib import Path
import numpy as np
from experiments.paths.direct import SOURCES, METHODS, inputs
import hashlib

def screen(root,cache):
    out=[]
    for i,src in enumerate(SOURCES):
        ctx=np.load('local/s1/'+src+'.npz')
        for j in range(8):
            f=np.load(root/f'{src}_{j}.npz')
            z,_=inputs(i,j)
            assert str(f['digest'])==hashlib.sha256(z.tobytes()).hexdigest()
            p=np.concatenate([f['samples'].reshape(-1,32),f['reference']])
            center=ctx['x'][j].astype(float).mean()
            scale=ctx['x'][j].astype(float).std()
            y=(p-center)/scale
            tags=np.concatenate([np.repeat(np.arange(len(METHODS)),192),
                                 np.full(512,len(METHODS))])
            pos=np.column_stack([np.full(len(y),i),np.full(len(y),j),tags,np.arange(len(y))])
            out.append((pos,z,y))
        print(src,flush=True)
    idx,z,y=[np.concatenate(v) for v in zip(*out)]
    cache.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache/'tail.npz',idx=idx,z=z,y=y)


if __name__=='__main__':
    screen(Path('local/s3'),Path('local/s4'))

