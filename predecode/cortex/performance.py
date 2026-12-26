"""Measure the actual output of a frozen decoder after an intervention on its residual stream."""
from export import *
import adapter as ad
import csv
def apply(x,p,Q):
    # x = [batch, length, n*d] and Q = [n, d, d]. Every port has a separate orthogonal map.
    n,d=Q.shape[:2]
    return t.einsum('btna,nac->btnc',x.reshape(*x.shape[:2],n,d)[:,:,p],Q).reshape_as(x)
def expansion(a,dev):
    return [t.as_tensor(v,device=dev) for v in a]
def features(z,p,q,solutions,methods):
    yield 'native',z
    hidden=apply(z,p,q)
    if 'broken' in methods:yield 'broken',hidden
    for name in methods:
        if name in ('broken','native'):continue
        if name=='oracle':pi=t.argsort(p);U=q[pi]
        elif name=='negative':pi,U=solutions['polar'];U=-U
        else:pi,U=solutions[name]
        yield name,apply(hidden,pi,U.transpose(1,2))
def last(m,h):
    return m.norm(h,'norm').to(m.E.dtype)
def compare_logits(m,models,truth,chunk=32):
    # All alternatives predict the same held-out tokens. Positions do not include the first four queries of a segment.
    y=truth[:,5:].reshape(-1)
    final={k:v[:,4:-1].flatten(0,1) for k,v in models.items()}
    stats={k:[] for k in models}
    for i in range(0,len(y),chunk):
        gold=y[i:i+chunk,None]
        for k,v in final.items():
            logits=F.linear(v[i:i+chunk],m.head).float()
            logp=logits.log_softmax(1)
            pred=logp.argmax(1,keepdim=True)
            if k=='native':
                base_pred=pred;ref=logp;px=ref.exp()
            features=t.stack([(pred==base_pred).float().flatten(),(pred==gold).float().flatten(),
                    -logp.gather(1,gold).flatten(),(px*(ref-logp)).sum(1)],1)
            stats[k].append(features.cpu().numpy())
    return {k:np.concatenate(v).reshape(len(truth),-1,4) for k,v in stats.items()}
@t.inference_mode()
def evaluate(m,k,label,lang,n,methods,save,offset=0,bs=4,stride=1,chunk=32):
    assert stride==1
    t0=time.monotonic();dev=m.dev
    p,q,sols=ad.loadmap(label)
    p,q=expansion((p,q),dev)
    sols={k:expansion(v,dev) for k,v in sols.items()}
    ids=encoded(m,lang,n,offset)
    print('eval',m.tag,k,label,lang,n,'inputsha',hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),flush=True)
    arr=[]
    for j in range(0,n,bs):
        u=ids[j:j+bs];x=advance(m,m.E[u].float(),0,k)
        finals={};reuse=[]
        for name,v in features(x,p,q,sols,methods):
            if name=='oracle':
                err=((v-x).norm()/x.norm()).item()
                assert err<1.e-5,(err,name)
            previous=next((k0 for k0,v0 in reuse if t.equal(v,v0)),None)
            if previous is None:
                reuse.append((name,v))
                finals[name]=last(m,advance(m,v,k))
            else:finals[name]=finals[previous]
        z=compare_logits(m,finals,u,chunk)
        arr.append(z)
        print('eval',j+len(u),round(time.monotonic()-t0,1),{key:r.mean((0,1)).round(4).tolist() for key,r in z.items()},flush=True)
        a={key:np.concatenate([r[key] for r in arr]) for key in z}
        np.savez_compressed(save+'.npz',**a)
        with open(save+'.csv','w') as f:
            w=csv.writer(f);w.writerow(['model','layer','maps','text','method','n','agree','accuracy','nll','kl'])
            for key,vals in a.items():
                m1,m2,m3,m4=vals.astype('d').mean((0,1))
                w.writerow([m.tag,k,Path(label).name,lang,key,vals.shape[0]*vals.shape[1],100*m1,100*m2,m3,m4])
    return a
if __name__=='__main__':
    tag,lang,n=sys.argv[1:4];k=12
    label='reports/links/'+ad.tagof(tag,'wiki',lang,k,713424,4,'frame')
    m=reader.Decoder(tag,'cpu')
    evaluate(m,k,label,'valid',int(n),['broken','pca_signs','intertwiner','polar','oracle'],
      'results/native-'+tag+'-'+lang+'-pilot',bs=4)
