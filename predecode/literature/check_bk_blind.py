"""Recover four responses from anonymized row sets. No calls to a model.
Run with Python 3 and NumPy from /workspace/bridge/literature.
"""
from pathlib import Path
import numpy as np
import json,sys
from check_be import square,write,digest


def responses(select,indices):
    """Select one column per row by signed margins. Refuse a zero-margin row."""
    a,b=indices.T
    result=np.where(select>0.,a[:,None],b[:,None])
    result[select==0.]=-1
    return result


def estimate(z,*,known_split=None,known_pair=None):
    """This path only observes four numerical sample vectors, in arbitrary order.
    Outputs include plain baseline, leverage and pair-difference decoders.
    Optional known split and known pair control predictions are computed LAST.
    """
    n,k,v=z.shape
    assert k==4
    i=np.arange(n)
    y=z-z.mean(2,keepdims=True)
    mask=np.linalg.matrix_rank(y)==4
    u=np.zeros_like(y)
    x=y[mask]
    u[mask]=np.linalg.solve(x@x.transpose(0,2,1),x)
    p=y.transpose(0,2,1)@u
    h=p.diagonal(axis1=1,axis2=2)
    a,b=np.triu_indices(v,1)
    score=h[:,a]+h[:,b]-2*p[:,a,b]
    assert np.min(score)>-1.e-7 and np.max(score)<2.+1.e-7
    pred={};supp={}
    def one(name,inds,ok,more=False):
        j,g=inds.T
        w=u[i,:,j]-u[i,:,g]
        safe=ok&mask
        def put(key,ans):
            ans[~safe]=-1
            pred[key]=ans
            supp[key]=np.where(safe[:,None],inds,-1)
        put(name,responses(w,inds))
        if more:
            delta=z[i,:,j]-z[i,:,g]
            put(name+'-z',responses(delta,inds))
            put(name+'-z-center',responses(delta-delta.mean(1,keepdims=True),inds))

    def best(name,cond=None,more=False):
        x=score if cond is None else np.where(cond,score,-np.inf)
        m=x.max(1)
        ok=np.isfinite(m)&((x>=m[:,None]-1.e-10).sum(1)==1)
        win=x.argmax(1)
        return one(name,np.column_stack([a[win],b[win]]),ok,more=more)

    best('blind',more=True)
    high=np.argpartition(-h,1,axis=1)[:,:2]
    selected=np.min(np.take_along_axis(h,high,1),axis=1)
    one('diagonal',high,(h>=selected[:,None]-1.e-10).sum(1)==2)
    bare=z.argmax(2)
    bare[(z==z.max(2,keepdims=True)).sum(2)!=1]=-1
    pred['argmax']=bare
    first=bare.min(1);last=bare.max(1)
    valid=np.all((bare==first[:,None])|(bare==last[:,None]),axis=1)&(first!=last)
    supp['argmax']=np.where(valid[:,None],np.stack([first,last],1),-1)
    # Secondary decoder with an explicit 2+2 class prior.
    sign=np.sign(u[:,:,a]-u[:,:,b])
    balanced=np.all(sign!=0,axis=1)&(sign.sum(1)==0.)
    best('prior22',balanced)
    if known_split is not None:
        equal=np.all(sign==known_split[:,:,None],axis=1)
        opposite=np.all(sign==-known_split[:,:,None],axis=1)
        best('prior-groups',equal|opposite)
    if known_pair is not None:
        one('prior-pair',known_pair,mask)
    return pred,supp


def permute(z,r,scale=False):
    n,k,v=z.shape
    rows=np.argsort(r.uniform(size=(n,k)),axis=1)
    cols=np.argsort(r.uniform(size=(n,v)),axis=1)
    ix=np.arange(n)
    x=z[ix[:,None,None],rows[:,:,None],cols[:,None,:]]
    if scale:
        x=x*np.exp(r.normal(size=(n,4,1)))+5*r.normal(size=(n,4,1))
    return x,rows,cols


def compare(z,r):
    a,b=estimate(z)
    x,rows,cols=permute(z,r,True)
    y,g=estimate(x)
    for key in ('blind','diagonal','prior22'):
        pred=np.where(y[key]<0,-1,np.take_along_axis(cols,y[key],1))
        pair=np.where(g[key]<0,-1,np.take_along_axis(cols,g[key],1))
        assert np.array_equal(np.take_along_axis(a[key],rows,1),pred)
        assert np.array_equal(np.sort(pair,1),np.sort(b[key],1))
    return a,b


def unit():
    rng=np.random.default_rng(2160)
    n=112
    compare(rng.normal(size=(n,4,24)),rng)
    sign=np.sign(rng.normal(size=(n,4,1)))
    d=np.eye(28)[0]-np.eye(28)[1]
    z=rng.normal(size=(n,4,28))
    # Make the desired dictionary atom an exact linear combination of four rows.
    z[:,-1]=sign[:,-1]*(d-(sign[:,:-1]*z[:,:-1]).sum(1))
    pred,pairs=compare(z,rng)
    assert np.array_equal(pred['blind'],(sign[:,:,0]<0).astype(int))
    assert np.all(pairs['blind']==np.array([0,1]))
    pred,pairs=estimate(np.zeros((1,4,28)))
    assert np.all(pred['blind']==-1)
    print("verified row/column permutations, per-row positive scales and offsets, exact recovery, singular abstention",n)


def main(folder):
    raw=(folder/'bindings.json').read_bytes()
    assert digest(raw)=="78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d"
    guests=json.loads(raw)
    groups,index=square(guests['rows'])
    saved=folder/'scored.npz'
    assert digest(saved.read_bytes())=="9dec57cfda2eb4eff375c2ee5e08a77c6e803f2c2b0ab98937f1a722e4f36e1e"
    with np.load(saved,allow_pickle=False) as doc:
        scores=doc['stats'];labels=doc['methods'].tolist()
    names=['raw@8','raw@10','az@8','raw@6','raw@7','raw@9','raw@11','raw@12','early@8','feedback@8']
    result=[];strata=[]
    for name in names:
        z=scores[labels.index(name),index][:,:,6:].astype("d")
        x,rows,cols=permute(z,np.random.default_rng(902465))
        y=groups[:,2:]+(rows==1)*14+(rows==2)*14
        # The following controls pass real labels explicitly. Blind and prior22 never use them.
        lookup=np.argsort(cols,axis=1)
        want=np.take_along_axis(lookup,y,1)
        known=np.column_stack([want.min(1),want.max(1)])
        split=np.where(want==known[:,:1],1.,-1.)
        pred,pair=estimate(x,known_split=split,known_pair=known)
        assert np.array_equal(pair['blind'],estimate(x)[1]['blind'])
        assert np.array_equal(pred['blind'],estimate(x)[0]['blind'])
        def summary(key,idx):
            ans=pred[key][idx]
            exact=np.all(ans==want[idx],axis=1)
            exact4=np.sum(ans==want[idx],axis=1)
            both=np.all(np.sort(pair[key][idx],axis=1)==known[idx],axis=1)
            balanced=(ans[:,0,None]==ans).sum(1)==2
            assert np.all(~exact|both)
            return dict(method=name,decoder=key,n=len(ans),support=int(both.sum()),all4=int(exact.sum()),
                        rows=int(exact4.sum()),reverse4=int((both&(exact4==0)).sum()),
                        correct_pair22=int((both&balanced).sum()),abstain=int((ans<0).any(1).sum()))
        for key in pred:
            row=summary(key,np.arange(len(y)))
            result.append(row)
            for template in range(4):
                strata.append(dict(template=template,**summary(key,groups[:,1]==template)))
            print(name,key,'both',row['support'],'all4',row['all4'],'rows',row['rows'],flush=True)
    write('bk-blind.csv',result);write('bk-blind-frames.csv',strata)


if __name__=="__main__":
    unit()
    main(Path(sys.argv[1]))
