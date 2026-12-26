"""BO + BP. Statistical checks run on the raw token decisions and losses only (NumPy)."""
import numpy as np
from pathlib import Path
import csv,sys,json,hashlib

FOLDER=Path('reports/native/axis')
PLAN=json.loads((FOLDER/'inputs.json').read_text())
N=50000
METRICS=('nll','accuracy','agreement','kl')
ORIENT=np.array([-1.,1.,1.,-1.])
TAG={'muon':'axism','ouro':'axiso'}

def sign(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
def save(name,lines):
    out=Path('results')/(name+'.csv')
    with out.open('w') as f:
        w=csv.DictWriter(f,fieldnames=lines[0]);w.writeheader();w.writerows(lines)
    print(out,len(lines),flush=True)

def validate(labels,arr):
    assert labels[0]=='full' and len(set(labels))==len(labels)
    assert arr.shape[0]==len(labels) and arr.shape[-1]==4 and np.isfinite(arr).all()
    assert set(['patch','one','lead','nearest','raw','full','zero','round','bos']).issubset(labels)
    assert np.abs(arr[0,...,3]).max()<.00002
    assert np.all(arr[0,...,2]==1) and np.isin(arr[...,1:3],[0.,1.]).all()
    assert arr[...,3].min()>-.00015 and arr[...,0].min()>=-.00001
    assert not np.any((arr[...,0]<np.log(2)-1.e-5)&(arr[...,1]==0))
    assert np.all((arr[...,2]!=1)|(arr[...,1]==arr[0:1,...,1]))

def interval(sample,family=48):
    if not np.isfinite(sample).all():raise ValueError('Non-finite bootstrap')
    lo,a,b,hi=np.quantile(sample[1:],[.025/family,.025,.975,1-.025/family])
    return dict(value=sample[0],lo=a,hi=b,family=family,simlo=lo,simhi=hi,positive=int(lo>0))
def reconstruct(v,wt):
    rows=np.einsum('ij,kjm->ikm',wt,v,optimize=True)
    return np.concatenate([v.mean(1)[None],rows],axis=0)

def natural(path,tag,task,test=False,nrep=N):
    with np.load(path) as file:
        score=file['score'];labels=file['methods'].tolist();sha=str(file['signature'])
    check=PLAN[task]
    validate(labels,score)
    m,n,L,_=score.shape
    if not test:
        assert check['inputs'][tag]==sha and n==48 and L==91
    else:assert n==1 and L==8
    for name in ['flip','other','norm','negative','shift','axis4','axis16','patchfull','bosfull','token','minus']:
        assert name in labels
    v=score.mean(2,dtype='d')*np.array([1.,100.,100.,1.])
    weights=np.random.default_rng(128054).multinomial(n,[1/n]*n,size=nrep)/n
    values=reconstruct(v,weights)
    out=[];tests=[];effects=[];local=[]
    def z(key):return values[:,labels.index(key)]
    def at(key):return v[labels.index(key)]
    raw=z('raw');bos=z('bos')
    assert raw[:,3].min()>0
    base=dict(model=tag,data=task,documents=n,positions=n*L,draws=nrep)
    for k,j in enumerate(labels):
        for i,col in enumerate(METRICS):
            out.append(dict(**base,method=j,metric=col,**interval(values[:,k,i])))
        out.append(dict(**base,method=j,metric='share',**interval(1-values[:,k,3]/raw[:,3])))
        if j in ('one','patch','nearest','round','lead','bos','raw','full'):
            print(tag,task,j,np.round([*z(j)[0],1-z(j)[0,3]/raw[0,3]],5),flush=True)
        for ii in range(n):
            local.append(dict(model=tag,task=task,method=j,index=check['rows'][ii],**dict(zip(METRICS,v[k,ii]))))
    for j in ('one','patch'):
        q=z(j)
        cases={'half_KL':raw[:,3]*.5-q[:,3],'nll_raw':raw[:,0]-q[:,0],
               'nll_bos':bos[:,0]-q[:,0],'acc_bos':q[:,1]-bos[:,1]}
        for goal,r in cases.items():tests.append(dict(**base,candidate=j,goal=goal,**interval(r)))
        for b in labels:
            if b==j:continue
            dv=(q-z(b))*ORIENT
            record=(at(j)-at(b))*ORIENT
            for i,what in enumerate(METRICS):
                x=record[:,i]
                effects.append(dict(**base,candidate=j,reference=b,metric=what,**interval(dv[:,i]),
                                    won=int((x>0).sum()),lost=int((x<0).sum())))
        print(tag,task,j,'gates',[v['positive'] for v in tests[-4:]],flush=True)
    return out,tests,effects,local

def resample_grid(data,reps):
    # Independent template and name draws. Keep matched differences and order.
    # Shape [template, person, arms, metrics].
    r=np.random.default_rng(299485)
    m,n,a,b=data.shape
    s0=data.mean((0,1))
    v=data.reshape(m*n,-1)
    result=[s0[None]]
    for j in range(0,reps,1024):
        k=min(reps-j,1024)
        one=r.multinomial(m,[1/m]*m,size=k)
        two=r.multinomial(n,[1/n]*n,size=k)
        w=(one[:,:,None]*two[:,None,:]).reshape(k,-1)/(n*m)
        result.append((w@v).reshape(k,a,b))
    return np.concatenate(result)
def names(path,tag,test=False,nrep=N):
    with np.load(path) as r:
        score=r['score'];more=r['extra'];keys=r['methods'].tolist();f=r['frame'];bank=r['bank']
        fmt=r['format'];truth=r['truth'];sha=str(r['signature'])
    c=PLAN['names']['markers'][tag]
    validate(keys,score)
    assert score.shape==more.shape and np.isfinite(more).all() and len(bank)==len(set(bank))==48
    assert sign(bank)==c['bank'] and c['sequences']==sha
    if not test:assert len(f)==864 and sign(truth)==c['targets']
    assert np.all(np.isin(more[...,2],bank))
    pred,rank,slim,mass=more.transpose(2,0,1)
    assert rank.min()>=1 and mass.max()<=1.e-5 and (mass+score[...,0]>=-.0001).all()
    assert np.all((pred==bank[truth])==score[...,1])
    assert np.all((pred==pred[0])==score[...,2])
    if test:return [],[]
    cond=slim==bank[truth]
    observed=np.stack([100.*score[...,1],100.*cond,score[...,0],np.exp(mass),rank],-1)
    modes=keys.index('delete')
    stats=[];contrasts=[]
    for group in ['raw','space','later']:
        v=np.flatnonzero(fmt==group)
        assert np.array_equal(truth[v],np.tile(np.arange(48),6))
        assert np.array_equal(f[v],np.repeat(np.arange(6),48))
        if group!='later':
            for arr in (pred,slim):
                assert np.all(np.ptp(arr[modes,v].reshape(6,48),axis=1)==0)
            assert int(cond[modes,v].sum())==6
        res=resample_grid(observed[:,v].reshape(len(keys),6,48,5).transpose(1,2,0,3),nrep)
        labels=['accuracy','in_list','nll','mass','rank']
        for k,name in enumerate(keys):
            for i,q in enumerate(labels):
                stats.append(dict(model=tag,style=group,method=name,metric=q,people=48,templates=6,draws=nrep,
                                  **interval(res[:,k,i],family=1)))
            if name in ['patch','raw','lead','full','bos','delete','one','round']:
                print(tag,group,name,np.round(res[0,k],4),flush=True)
        for j in ['patch','one','round','lead']:
            x=res[:,keys.index(j)]
            for ctrl in ['bos','raw','lead','full','delete']:
                if j==ctrl:continue
                gap=(x-res[:,keys.index(ctrl)])*np.array([1.,1.,-1.,1.,-1.])
                for i,q in enumerate(labels):
                    contrasts.append(dict(model=tag,style=group,method=j,reference=ctrl,metric=q,
                                          people=48,templates=6,draws=nrep,**interval(gap[:,i],family=1)))
    return stats,contrasts
def cross_checks(tag,folder):
    summary=json.loads((folder/'bp-done.json').read_text())
    assert all(summary[k] for k in ['imdb','bills','xsum','names']) and max(summary['check'].values())<.00025
    bp=json.loads((FOLDER/(tag+'-patch.json')).read_text())
    assert (bp['row'],bp['column'])==tuple(summary['spec'][:2])
    with np.load(FOLDER/(tag+'-candidate.npz')) as x:
        labels=x['labels'].tolist();v=x['embeddings'];q=x['q']
    candidates=list(csv.DictReader(open(FOLDER/(tag+'-signal.csv'))))
    assert labels==[r['key'] for r in candidates]
    eligible=(v!=0).sum(1)==1
    assert np.array_equal(eligible,[int(c['nonzero'])==1 for c in candidates])
    best=np.argmin([float(r['joint']) if one else np.inf for r,one in zip(candidates,eligible)])
    j=int(np.abs(v[best]).argmax());assert j==bp['column'] and v[best,j]==summary['spec'][3]
    assert np.abs(q).argmax()==np.abs(v[labels.index('one')]).argmax()
    print(tag,'locked',labels[best],j,v[best,j],summary['elapsed'],flush=True)
def main(tag):
    root=Path('data')/TAG[tag]
    cross_checks(tag,root)
    allrows=[[],[],[],[]]
    for task in ('imdb','bills','xsum'):
        for cap,line in zip(allrows,natural(root/(task+'.npz'),tag,task)):cap.extend(line)
    assert len(allrows[1])==24
    for k,r in zip(('tasks','tests','contrasts','documents'),allrows):save('bp-'+tag+'-'+k,r)
    for k,r in zip(('names','memory'),names(root/'names.npz',tag)):save('bp-'+tag+'-'+k,r)

def selftest():
    data=np.arange(4*5*2*3,dtype=float).reshape(4,5,2,3)
    boot=resample_grid(data,50)
    assert np.array_equal(boot[0],data.mean((0,1)))
    rng=np.random.default_rng(299485)
    a=rng.multinomial(4,[.25]*4,50);b=rng.multinomial(5,[.2]*5,50)
    for x,y,z in zip(a,b,boot[1:]):
        manual=np.repeat(np.repeat(data,x,axis=0),y,axis=1).mean((0,1))
        np.testing.assert_allclose(manual,z,rtol=0.,atol=1.e-10)
    path=Path('cache/bp-control')
    natural(path/'imdb.npz','muon','imdb',True,120)
    names(path/'names.npz','muon',True,120)
    print('two-way bootstrap and reduced end-to-end packet, software test only')
if __name__=='__main__':
    for tag in sys.argv[1:] or TAG:
        if tag=='--test':selftest()
        else:main(tag)
