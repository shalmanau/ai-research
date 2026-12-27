"""Audit original fixed-origin controls and contrast stepwise recomputation."""
import csv, io, gzip, json, os, subprocess, tempfile
from pathlib import Path
import numpy as np

M=('first2','first8','first','last','source','near')
W=(8,16,32)


def compare(name,exe):
    ref={}
    with gzip.open('../results/cq-'+name+'-held.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            ref[int(r['id'])]=r
    advisor={}
    with gzip.open('../results/cr-'+name+'-held.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['method']=='learn2':
                advisor[int(r['id'])]=[int(r['g'+str(w)]) for w in W]
    assert set(ref)==set(advisor)
    proc=subprocess.run([exe,'../cache/cq/'+name+'-held.bin'],capture_output=True,check=True)
    data=np.loadtxt(io.BytesIO(proc.stdout),dtype=np.int64)
    assert len(set(data[:,0]))==len(ref)==len(data)
    ids=data[:,0]
    group,gidx=np.unique([int(ref[i]['group']) for i in ids],return_inverse=True)
    packet=data[:,1:].reshape(-1,len(M),7)
    expected=np.asarray([[[int(ref[i][m+'_wrong']),*(int(ref[i][m+'_w'+str(w)]) for w in W)]
                           for m in M] for i in ids])
    assert np.array_equal(expected,packet[:,:,[0,1,3,5]])
    x=np.array([advisor[i] for i in ids])
    m=len(group)
    boot=np.random.default_rng(358383).multinomial(m,[1/m]*m,size=10000).astype(float)
    rows=[]
    for j,key in enumerate(M):
        for k,w in enumerate(W):
            a=packet[:,j,1+2*k]
            b=packet[:,j,2+2*k]
            c=x[:,k]
            bb=np.bincount(gidx,weights=b)
            cc=np.bincount(gidx,weights=c)
            ss=100*(1-(boot@cc)/(boot@bb))
            lo,hi=np.percentile(ss,[2.5,97.5])
            rows.append(dict(method=key,w=w,fixed=int(a.sum()),stepwise=int(b.sum()),
                stepwise_saving=100*(1-float(b.sum()/a.sum())),paid=int(c.sum()),
                paid_vs_stepwise=100*(1-float(c.sum()/b.sum())),lo=float(lo),hi=float(hi)))
    print(name,[(r['method'],r['fixed'],r['stepwise'],round(r['paid_vs_stepwise'],3)) for r in rows if r['w']==16],flush=True)
    return dict(rows=len(ids),groups=m,exact_fixed_equal=True,contrasts=rows)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        exe=str((Path(tmp)/'suffix').resolve())
        subprocess.run(['g++','-std=c++17','-Wall','-O3','review_suffix.cpp','-o',exe],check=True,
                       env={**os.environ,'TMPDIR':str(Path(tmp).resolve())})
        out={name:compare(name,exe) for name in ('cie','hef')}
    Path('review_suffix.json').write_text(json.dumps(out,indent=2)+'\n')
