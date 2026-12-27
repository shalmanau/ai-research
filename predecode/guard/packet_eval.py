"""Replay the exact same stochastic outputs with both full and truly serialized draft packets."""
import numpy as np,sys,json,gzip
from pathlib import Path
from guard.packet import SIZES,size
from guard.race_sparse import LIMITS
from guard.race_eval import read,save,steps,samples,mean_diff,reduction,constant
REFERENCE={'ms':'data/cklocal/ck-ms.json.gz','uq':'data/clqwen/ck-uq.json.gz'}
def evaluate(file,partial=False):
    meta,rows,checks=read(file)
    name=meta['pair'];v=meta['dim']
    if not partial:assert len(rows)==128
    prev,other,a=read(REFERENCE[name])
    assert prev['cases']==meta['cases'] and prev['dim']==v
    for p,r in zip(rows,other):assert (p['prompt_sha'],p['index'],p['domain'])==(r['prompt_sha'],r['index'],r['domain'])
    mismatches=sum(z['output_sha']!=q['output_sha'] for z,q in zip(rows,other))
    ranks=sum(z['r']!=q['r'] for z,q in zip(rows,other))
    print(name,len(rows),'output mismatches',mismatches,'rank mismatches',ranks,'checks',len(checks))
    ix=samples(rows,n=20000)
    total=np.asarray([r['n'] for r in rows])
    assert all(len(r['q8'])==r['n']==len(r['cut'])==len(r['residual']) for r in rows)
    dense=[np.asarray(z['r']) for z in rows]
    tree=constant()['risk1/3'][:8]
    def calls(w):
        s=[steps(bytes(np.asarray(x,dtype=np.uint8)),tree) for x in w]
        assert all(not l for h,l in s)
        return np.asarray([h[-1] for h,l in s])
    def test(mode,tag,control,treated,payload,kmax):
        c=calls(control);u=calls(treated)
        saving,lc,hc=reduction(u,c,ix)
        for width in (1,2,4,8,16):
            if width>kmax:continue
            outcomes=np.asarray([[sum(a<=width),sum(b<=width),sum((a<=width)&(b>width)),sum((a>width)&(b<=width))] for a,b in zip(control,treated)])
            before,after,lost,found=outcomes.sum(0)
            assert before-lost+found==after
            effect,lo,hi=mean_diff(outcomes[:,0],outcomes[:,1],total,ix)
            r=dict(pair=name,method=mode,ref=tag,k=width,n=len(total),tokens=total.sum(),bytes=payload,
             vs_fp32=4*v/payload,hits_before=before,hits_after=after,broken=lost,fixed=found,loss_pp=100*effect,lo=100*lo,hi=100*hi,
             calls_before=c.sum(),calls_after=u.sum(),saving=saving,lo_calls=lc,hi_calls=hc,output_mismatch=mismatches,rank_mismatch=ranks)
            out.append(r)
            if width==4:
                print(mode,tag,'bytes',payload,'ratio',round(r['vs_fp32'],2),'hits',before,after,'losses',lost,'gains',found,
                      'pp %.4f [%.4f %.4f]'%(100*effect,100*lo,100*hi),'calls',c.sum(),u.sum())
    out=[]
    test('residual','full',dense,[np.asarray(z['residual']) for z in rows],4*v,16)
    for k,j in enumerate(SIZES):
        raw=[np.asarray([w[LIMITS.index(j)][2] for w in z['cut']]) for z in rows]
        decoded=[np.asarray([w[k] for w in z['q8']]) for z in rows]
        payload=(size(v)+1)*j
        test('packet'+str(j),'full',dense,decoded,payload,j)
        test('packet'+str(j),'top'+str(j),raw,decoded,payload,j)
    if not partial:save('ct-'+name,out)
if __name__=='__main__':
    for fp in sys.argv[1:]:evaluate(fp)
