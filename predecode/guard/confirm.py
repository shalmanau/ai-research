"""Reproduce the two widths and all planned replay comparisons after downloading the caches."""
import os,tempfile,subprocess,sys,gzip,shutil,csv,time
from pathlib import Path
import numpy as np
from guard.eval import read,summarize
from guard.closure_eval import evaluate
from guard.data import CACHE,checksum
def contrasts(file,nboot=20000):
    z=read(file)
    devs=('reinvest','fused','safe','always','zero','plus')
    compare=('deep','first','repeat','bank','always','fused')
    modes=list(dict.fromkeys(devs+compare))
    pairs=[(x,y) for x in devs for y in compare if x!=y]
    p=np.asarray([[modes.index(x),modes.index(y)] for x,y in pairs])
    rng=np.random.default_rng(128973)
    tag=z['deep']['task'];weights=np.unique(tag)
    fields=['calls','positions']
    pos=lambda q:q['calls']+q['nodes']
    values=np.stack([np.stack([z[a]['calls'],pos(z[a])],axis=-1) for a in modes],axis=1).astype(float)
    names=['chat','math','code','stem']
    for name in ('reinvest','zero','zero_bank'):
        assert z[name]['prefix_excess'].max()==0
    for name in ('safe','plus','safe_bank','safe_recent','fused_base','bad_safe','safe_leader'):
        assert z[name]['prefix_excess'].max()<=1
    assert np.array_equal(z['deep']['calls'],z['deep']['ref'])
    def gain(x):
        return 100*(1-x[...,p[:,0],:]/x[...,p[:,1],:])
    full=[];intervals=np.zeros((nboot,len(pairs),2))
    for t in weights:
        v=values[tag==t];a=v.reshape(len(v),-1)
        full.append(gain(v.sum(0)))
        print('boot',names[t],len(a),flush=True)
        for offset in range(0,nboot,128):
            b=min(128,nboot-offset)
            choices=rng.integers(len(a),size=(b,len(a)))
            repeats=np.array([np.bincount(r,minlength=len(a)) for r in choices],dtype=float)
            avg=(repeats@a).reshape(b,len(modes),-1)
            intervals[offset:offset+b]+=gain(avg)/len(weights)
    full=np.asarray(full)
    lo,hi=np.percentile(intervals,[2.5,97.5],axis=0)
    overall=gain(values.sum(0))
    estimates=full.mean(0)
    q=np.quantile(np.max(np.abs(intervals-estimates[None]),axis=(1,2)),.95)
    out=[]
    for i,(a,b) in enumerate(pairs):
        for j,k in enumerate(fields):
            x=values[:,modes.index(a),j];base=values[:,modes.index(b),j]
            row=dict(mode=a,ref=b,measure=k,n=len(x),value=int(x.sum()),baseline=int(base.sum()),
                  overall_pct=overall[i,j],macro_pct=estimates[i,j],lo=lo[i,j],hi=hi[i,j],
                  family_lo=estimates[i,j]-q,family_hi=estimates[i,j]+q,wins=int((x<base).sum()),
                  tie=int((x==base).sum()),losses=int((x>base).sum()),worst=int((x-base).max()),
                  **{names[t]+'_pct':full[u,i,j] for u,t in enumerate(weights)})
            out.append(row)
            if a=='reinvest' and b in ('deep','fused','always'):
                print(a,b,k,'%.3f [%.3f,%.3f]'%(row['macro_pct'],row['lo'],row['hi']),'lost',row['losses'],flush=True)
    nam=Path(str(file).removesuffix('.gz')).with_suffix('.paired.csv')
    with nam.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)

def run(compilers,part,width,kind):
    stem=kind+'-'+part+str(width)
    dst=Path('results')/(stem+'.csv.gz');print('start',stem,time.strftime('%T'),flush=True)
    if not dst.exists():
        chunk=dst.with_suffix('.partial')
        with chunk.open('wb') as out,gzip.GzipFile(filename='',fileobj=out,mode='wb',compresslevel=5,mtime=0) as archive:
            with subprocess.Popen([str(compilers[kind]),str(CACHE/'bank.bin'),str(CACHE/(part+'.bin')),str(width)],stdout=subprocess.PIPE) as p:
                shutil.copyfileobj(p.stdout,archive,1024*1024)
                assert p.wait()==0
        chunk.replace(dst)
    print(dst,checksum(dst),flush=True)
    if kind=='by':
        summarize(dst);contrasts(dst)
    else:evaluate(dst)
    print('done',stem,time.strftime('%T'),flush=True)
def main(parts):
    Path('results').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        compilers={}
        for tag,name in [('by','bench'),('cc','closure')]:
            exe=Path(td)/name
            subprocess.run(['g++','-std=c++17','-O3','guard/'+name+'.cpp','-o',str(exe)],check=True)
            compilers[tag]=exe
        for width in [4,8]:
            for kind in ('by','cc'):
                for part in parts:run(compilers,part,width,kind)
if __name__=='__main__':main(sys.argv[1:] or ['held','alt'])
