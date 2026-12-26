"""Common comparisons for recurrent decoders. Printed metrics always use a complete vocabulary."""
from short import *
def read(m,x,bs=8):
    return t.cat([m.exit(v) for v in x.split(bs)])
def last_control(m,z,k,a):
    # avoid a denominator of zero when step 1 itself is requested
    assert 0<=a<k
    return z[k]-z[a]
def controls(m,cal,target,k,methods=None,bs=8):
    x,p=target
    assert len(x)==k+1
    y=x[k];D=m.L-k
    k0=min(max(1,k//5),k-1)
    if methods is None:
        methods=['raw','offset','diag','repeat','last','global-path','path','last2']
    for name,h in estimators(m,cal,target,k,methods):yield name,read(m,h,bs)
    ha=read(m,x[k0],bs);hk=read(m,y,bs)
    for omega in (.5,.75,1.):
        yield 'loopcd-h-'+str(omega),read(m,y+omega*last_control(m,x,k,k0),bs)
        yield 'loopcd-logit-'+str(omega),hk+omega*(hk-ha)
    yield 'loopcd-low',hk-.2*ha
    yield 'loopcd-high',hk-.3*ha
def matrix(m,ref,final,u,chunk=128):
    # Retain exactly one vocabulary-sized reference chunk. Fold all readouts except the head first.
    y=u[:,1:].reshape(-1)
    inputs={k:h[:,:-1].flatten(0,1) for k,h in final.items()}
    keys=list(inputs)
    gold=ref[:,:-1].flatten(0,1)
    stats=[]
    for j in range(0,len(y),chunk):
        w=y[j:j+chunk];h=m.unembed(gold[j:j+chunk]);best=h.argmax(1)
        p=h.log_softmax(1);px=p.exp();vals=[]
        for key in keys:
            g=h if final[key] is ref else m.unembed(inputs[key][j:j+chunk])
            b=g.argmax(1)
            q=p if g is h else g.log_softmax(1)
            vals.append(t.stack([b==best,b==w,-q.gather(1,w[:,None]).view(-1),
                                (px*(p-q)).sum(1)],-1))
        stats.append(t.stack(vals).cpu().numpy())
    return dict(zip(keys,np.concatenate(stats,axis=1).reshape(len(keys),len(u),-1,4)))
def results(m,dest,meta,stats,rows):
    for name,arr in stats.items():
        a,b,c,d=arr.astype('d').mean((0,1));key=str(meta['k'])+'-'+name
        row=dict(model=m.tag,**meta,key=name,agree=a*100,accuracy=b*100,nll=c,kl=d,ppl=np.exp(c),positions=arr.shape[0]*arr.shape[1])
        print(m.tag,meta['test'],key,'acc,nll,kl',np.round([100*b,c,d],5).tolist(),flush=True)
        rows.append(row)
        np.savez_compressed(dest/(key+'.npz'),values=arr)
    record(dest,rows)
@t.inference_mode()
def panel(tag,train,test,dest,n=2,nq=2,T=128,ks=None,dev='cpu',bs=8):
    tic=time.monotonic();m=model(tag,dev);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    if ks is None:ks=[m.L//2]
    v=ids(m,train,n,T);u=ids(m,test,nq,T)
    z,p=trace(m,t.cat([v,u]),bs)
    cal=([x[:n] for x in z],p[:n]);target=([x[n:] for x in z],p[n:])
    z=target[0];goal=z[-1];gold=read(m,goal,bs)
    rows=[]
    for k in ks:
        short=target[0][:k+1],target[1]
        h={'native':gold,**dict(controls(m,cal,short,k,bs=bs))}
        for name,val in h.items():print(k,name,'readout rel',float((val-gold).norm()/gold.norm()),flush=True)
        print('before head',round(time.monotonic()-tic,2),flush=True)
        stats=matrix(m,gold,h,u)
        results(m,dest,dict(train=train,test=test,n=n,nq=nq,T=T,k=k),stats,rows)
        print('after head',round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    panel('llama','train','validation','reports/native/devllama')
