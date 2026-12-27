"""LZP on prerecorded CQ predictions, with independent enumeration tests."""
from collections import Counter
import csv,gzip,io,json,itertools,struct,tempfile,subprocess,os
from pathlib import Path
import numpy as np

def oracle(x,y,sep):
    text=x+((262143,) if sep else ())
    def guess(t,i):
        start=0
        while start<len(t):
            factor=1
            for n in range(1,len(t)-start+1):
                if any(t[j:j+n]==t[start:start+n] for j in range(start)):
                    factor=n
                else:break
            start+=factor
        suffix=t[-factor:]
        electors=[t[j+factor] for j in range(len(t)-factor) if t[j:j+factor]==suffix]
        fallback=x[i] if i<len(x) else t[-1]
        if not electors:return [fallback]*3
        count=Counter(electors)
        best=max(count.values())
        top=[a for a in electors if count[a]==best]
        return [min(top),top[-1],fallback if fallback in top else top[-1]]
    ans=[]
    for i,a in enumerate(y):
        ans.extend(guess(text,i))
        text+=(a,)
    return ans


def compact_input(i,x,y):
    return struct.pack('<IIIQ'+'I'*(len(x)+len(y)),0,len(x),len(y),i,*x,*y)


def small(exe):
    pairs=[]
    for p in range(1,5):
        for n in range(1,6):
            for r in itertools.product((0,1),repeat=p+n):
                pairs.append((r[:p],r[p:]))
    raw=b''.join(compact_input(i,x,y) for i,(x,y) in enumerate(pairs))
    result=subprocess.run([exe,'check'],input=raw,capture_output=True,check=True)
    records=result.stdout.decode().splitlines()
    assert len(records)==len(pairs)
    for i,rec in enumerate(records):
        x,y=pairs[i]
        assert list(map(int,rec.split()))==[i]+oracle(x,y,False)+oracle(x,y,True)
    return dict(binary_pairs=len(pairs),prefixes_two_modes=2*sum(len(y) for x,y in pairs))


def separation(exe):
    summary=[]
    for k in range(2,11):
        x=[1]
        for j in range(k,0,-1):
            x.extend(([0]*j+[1])*(3**(k-j)))
        # A unique final token forces a new LZ77 phrase at the target boundary.
        x.append(2)
        y=[0]*k
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            raw=Path(tmp)/'fixed.bin';raw.write_bytes(compact_input(k,x,y))
            got=subprocess.run([exe,str(raw)],capture_output=True,check=True).stdout
        z=np.fromstring(got.decode(),dtype=np.int64,sep=' ')[1:].reshape(6,4)
        counts=[int(c) for c in z[:,0]]
        assert min(counts)>=k-1
        for j in range(1,k):
            ones=sum(3**(k-t) for t in range(j,k+1))
            zeros=sum((t-j)*3**(k-t) for t in range(j,k+1))
            assert ones>zeros
        summary.append(dict(k=k,source_len=len(x),deleted=1,errors=counts))
    return summary


def compare(name,exe):
    ref={}
    with gzip.open('../results/cq-'+name+'-held.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            ref[int(r['id'])]=r
    advisor={}
    W=(8,16,32)
    with gzip.open('../results/cr-'+name+'-held.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['method']=='learn2':
                advisor[int(r['id'])]=[int(r['g'+str(w)]) for w in W]
    proc=subprocess.run([exe,'../cache/cq/'+name+'-held.bin'],capture_output=True,check=True)
    data=np.loadtxt(io.BytesIO(proc.stdout),dtype=np.int64)
    assert len(set(data[:,0]))==len(ref)==len(data) and set(ref)==set(advisor)
    ids=data[:,0]
    group,gidx=np.unique([int(ref[i]['group']) for i in ids],return_inverse=True)
    packet=data[:,1:].reshape(-1,6,4)
    strict=np.asarray([[int(ref[i]['strict_w'+str(w)]) for w in W] for i in ids])
    paid=np.array([advisor[i] for i in ids])
    m=len(group)
    boot=np.random.default_rng(358383).multinomial(m,[1/m]*m,size=10000).astype(float)
    rows=[]
    for j,key in enumerate(('min','latest','cursor','sep_min','sep_latest','sep_cursor')):
        for k,w in enumerate(W):
            a=packet[:,j,k+1]
            b=strict[:,k]
            c=paid[:,k]
            aa=np.bincount(gidx,weights=a)
            cc=np.bincount(gidx,weights=c)
            ss=100*(1-(boot@cc)/(boot@aa))
            lo,hi=np.percentile(ss,[2.5,97.5])
            rows.append(dict(method=key,w=w,lzp=int(a.sum()),lzp_errors=int(packet[:,j,0].sum()),
                strict=int(b.sum()),paid=int(c.sum()),
                paid_vs_lzp=100*(1-float(c.sum()/a.sum())),lo=float(lo),hi=float(hi)))
    print(name,[(r['method'],r['lzp'],r['strict'],r['paid']) for r in rows if r['w']==16],flush=True)
    return dict(rows=len(ids),groups=m,contrasts=rows)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        exe=str((Path(tmp)/'lzp').resolve())
        subprocess.run(['g++','-std=c++17','-Wall','-O3','review_lzp.cpp','-o',exe],check=True,
                       env={**os.environ,'TMPDIR':str(Path(tmp).resolve())})
        out=dict(check=small(exe),separation=separation(exe))
        print(out['check'],out['separation'][-1],flush=True)
        for name in ('cie','hef'):out[name]=compare(name,exe)
    Path('review_lzp.json').write_text(json.dumps(out,indent=2)+'\n')
