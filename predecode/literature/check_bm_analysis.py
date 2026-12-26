"""Independent analysis of anonymous BM predictions. Only archived outputs required."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import csv,sys,json,hashlib
HERE=Path(__file__).resolve().parent
DIGEST={'ioi':'72eb12d30f459ae55ca437a5245c9b36da16d7496bc139bda11f051f3db5c724',
        'be':'b5d4a7a0c4687896cf83afd39f1082b6e929daf2418619a5ecdadd73d52a39c7'}
INPUT_SHA='e3080b5393ad03f1d332a0682dd8ff8ac93c3d84dddc0c17ed2d73ccf50607d7'
LIMIT={('be','full'):(.30,.10),('ioi','full'):(.10,.05),('ioi','bank'):(.25,.10)}
LABELS=['diam64','cert64','diag','l1','row','split22']
BOOT=50000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with np.load(path,allow_pickle=False) as ff:return {k:ff[k] for k in ff.files}


def save(name,items):
    with (HERE/f'bm-audit-{name}.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=items[0]);out.writeheader();out.writerows(items)


def pair_decoder(pool,gram,bank,a,b):
    # The bank subset is NOT recentered when the Gram matrix is from the full vocabulary.
    # All selection and assignment below use only differences of columns.
    d=pool.astype(float)
    n,m,_=d.shape
    scale=gram.diagonal(axis1=-2,axis2=-1)**.5
    ok=np.all(scale>0,axis=1)
    scale=np.where(scale>0,scale,1.)
    g=gram/scale[:,None,:]/scale[:,:,None]
    ev=np.linalg.eigvalsh(g)
    ok&=ev[:,0]>1.e-12
    d=(d-d[:,:,:1])/scale[:,:,None]
    # Stable factorization also works when some groups need abstaining.
    u=np.linalg.solve(np.where(ok[:,None,None],g,np.eye(m)),d)
    k=d.transpose(0,2,1)@u
    h=k.diagonal(axis1=-2,axis2=-1)
    j,r=np.triu_indices(len(bank),1)
    s=h[:,j]+h[:,r]-k[:,j,r]-k[:,r,j]
    idx=np.argmax(s,axis=1); ii=np.arange(n)
    upper=s[ii,idx].copy()
    s[ii,idx]=-np.inf
    good=ok&(upper-s.max(-1)>1.e-10)
    def decode(x,y,mask):
        margin=u[ii,:,x]-u[ii,:,y]
        p=np.where(margin>0.,bank[x,None],bank[y,None])
        return np.where(mask[:,None]&(margin!=0.),p,-1)
    return decode(j[idx],r[idx],good),decode(a,b,ok),float(np.min(ev[:,0]))


def frequencies(ids):
    _,h=np.unique(ids,axis=0,return_counts=True)
    return len(h),int(h.min()),int(h.max())


def score(pred,ans):
    p=pred.astype(int)
    z=p==ans
    L,R=ans[:,0,None],ans[:,1,None]
    covered=np.all(p>=0,axis=1)
    inpair=(p==L)|(p==R)
    support=inpair.all(1)&(p==L).any(1)&(p==R).any(1)
    correct=z.all(1)
    assert np.all(covered>=support) and np.all(support>=correct)
    return dict(n=len(p),all4=int(correct.sum()),support=int(support.sum()),valid=int(covered.sum()),
                all4_rate=correct.mean(),row_accuracy=z.mean(),row_in_pair=inpair.mean(),
                all_wrong=int((~z).all(1).sum())),correct


def bootstrap(tag,domain,gold,hits,plain):
    q=np.stack([hits,hits.astype(float)-plain],axis=-1).astype(float)
    if tag=='be':
        ids=np.unique(np.sort(gold,axis=1),axis=0,return_inverse=True)[1].ravel()
        q=np.stack([q[ids==i].mean(0) for i in np.unique(ids)])
    labels,counts=np.unique(q,axis=0,return_counts=True)
    rng=np.random.default_rng(26)
    distribution=rng.multinomial(len(q),counts/counts.sum(),size=BOOT)@labels/len(q)
    ci=np.quantile(distribution,[.025/6,.025,.975,1.-.025/6],axis=0).T
    out=[]
    for j,key in enumerate(('all4','gain')):
        lo6,lo,hi,hi6=ci[j]
        point=q[:,j].mean()
        cutoff=LIMIT[tag,domain][j]
        out.append(dict(set=tag,scope=domain,metric=key,clusters=len(q),point=point,lo=lo,hi=hi,
           lo6=lo6,hi6=hi6,required=cutoff,pass_point=int(point>=cutoff-1.e-12),
           pass_lower=int(lo6>=cutoff-1.e-12),wins=int(np.sum(hits&~plain)),losses=int(np.sum(plain&~hits))))
    return out


def evaluate(root,tag,smoke):
    main=root/f'{tag}.npz';side=root/f'{tag}-blind.npz'
    print(tag,'sha',sha(main),sha(side),flush=True)
    raw,ext=read(main),read(side)
    pairs=raw['answers'];answers=pairs[:,[0,1,1,0]]
    methods=list(raw['methods']);M,N=len(methods),len(pairs)
    assert methods==list(ext['methods']) and len(set(methods))==M
    assert LABELS==list(ext['labels'])
    bank=raw['bank'];b=len(bank)
    assert b==len(set(bank)) and np.isin(answers,bank).all() and (pairs[:,0]!=pairs[:,1]).all()
    assert np.max(bank)<128256 and np.min(bank)>=0
    frames=raw['frames']
    if not smoke:
        assert (M,N,b,len(np.unique(frames)))=={'be':(20,672,28,4),'ioi':(27,1000,44,9)}[tag]
        assert str(raw['digest'])==DIGEST[tag]
        freq=frequencies(np.sort(pairs,axis=1))
        assert (freq==(14,48,48) if tag=='be' else freq[0]==606)
    order=ext['row_permutation'].reshape(-1,4)
    assert np.all(np.sort(order,axis=1)==np.arange(4))
    distinct=frequencies(order)
    if not smoke:assert distinct[0]==24
    print(tag,M,N,b,'row permutations',distinct,flush=True)
    assert raw['metrics'].shape==(M,N,4,7) and np.isfinite(raw['metrics']).all()
    assert ext['pred'].shape==ext['restricted'].shape==(M,N,6,4)
    assert ext['gram'].shape==(M,N,4,4) and np.isfinite(ext['gram']).all()
    assert np.array_equal(ext['restricted'][:,:,0],ext['restricted'][:,:,1])
    assert np.isin(ext['restricted'],np.r_[-1,bank]).all()
    assert ext['pred'].min()>=-1 and ext['pred'].max()<128256
    assert np.all((ext['pred'][:,:,1]<0)|(ext['pred'][:,:,0]==ext['pred'][:,:,1]))
    lookup={int(k):i for i,k in enumerate(bank)}
    ia,ib=np.array([[lookup[int(v)] for v in x] for x in pairs]).T
    files=json.loads((root/f'{tag}-pool.json').read_text())
    assert len(files)==M
    vals=[];strata=[];bound=[];checks=[]
    for i,name in enumerate(methods):
        file=root/f'{tag}-pool-{i:02d}.npz';assert sha(file)==files[file.name]
        part=read(file);assert str(part['method'])==name
        p=part['logits'].astype('d')
        assert p.shape==(N,4,b) and np.isfinite(p).all()
        met=raw['metrics'][i].astype('d')
        x=p[np.arange(N)[:,None,None],np.arange(4)[None,:,None],np.stack((ia,ib),1)[:,None,:]]
        assert np.array_equal(x,met[:,:,-2:])
        assert np.max(np.abs(np.diff(met[:,:,3:5]+x,axis=-1)))<1.e-4
        if name=='raw@8':print(tag,name,'matching answer logits',flush=True)
        full=ext['gram'][i]
        assert np.max(abs(full-full.transpose(0,2,1)))<=1.e-10*abs(full).max()
        delta=met[:,:,5]-met[:,:,6]
        narrow=p-p.mean(2,keepdims=True)
        small=narrow@narrow.transpose(0,2,1)
        fullbank,knownF,minF=pair_decoder(p,full,bank,ia,ib)
        replay,knownS,minS=pair_decoder(p,small,bank,ia,ib)
        if minF>1.e-12:
            ref=np.linalg.solve(full,delta[:,:,None]).squeeze(2)
            assert np.array_equal(np.where(ref>0,pairs[:,0,None],pairs[:,1,None]),knownF)
        mismatch=int((replay!=ext['restricted'][i,:,0]).any(1).sum())
        assert mismatch==0,(tag,name,mismatch)
        checks.append(dict(set=tag,method=name,replayed=N,mismatch=mismatch,minF=minF,minS=minS))
        for scope in ('full','bank'):
            rich=scope=='full'
            orig=met[:,:,0].astype(int) if rich else bank[p.argmax(2)]
            selected=ext['pred' if rich else 'restricted'][i]
            variants={'plain':orig,**{key:selected[:,j] for j,key in enumerate(LABELS)},
                      'known':knownF if rich else knownS}
            if not rich:variants['fullgram']=fullbank
            hit={}
            for key,output in variants.items():
                res,h=score(output,answers)
                hit[key]=h
                vals.append(dict(set=tag,scope=scope,method=name,decoder=key,**res))
                if name in ('raw@8','raw@10','az@8'):
                    for f in np.unique(frames):
                        take=(frames==f)
                        piece,_=score(output[take],answers[take])
                        strata.append(dict(set=tag,scope=scope,method=name,decoder=key,frame=f,**piece))
            if name=='raw@8' and (tag,scope) in LIMIT:
                block=bootstrap(tag,scope,pairs,hit['diam64'],hit['plain'])
                bound.extend(block)
                for row in block:print(row,flush=True)
    print(tag,'exact replay on small vocab',N*M,'quadruplets',flush=True)
    return vals,strata,bound,checks


if __name__=='__main__':
    assert sha(HERE.parent/'native'/'bk_blind.py')==INPUT_SHA
    root=Path(sys.argv[1]);smoke='--smoke' in sys.argv
    tables=[evaluate(root,tag,smoke) for tag in (('be',) if smoke else ('be','ioi'))]
    if not smoke:
        for key,data in zip(['scores','frames','intervals','diagnostic'],zip(*tables)):
            save(key,[item for part in data for item in part])
