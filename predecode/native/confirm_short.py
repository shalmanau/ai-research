"""Carry the very first schedule into two held-out streams without tuning any parameters."""
from schedule_fit import *
from scheduler_controls import early
from timegrid import readout
import hashlib,csv
def summarize(table):
    rows=[]
    for domain,M in table.items():
        obs=np.concatenate(M,1).astype('d')
        names=['full','raw','leading','analytical','noise24']
        for k,r in zip(names,obs):
            a,b,c,d=r.mean((0,1))
            rows.append(dict(text=domain,blocks=r.shape[0],positions=r.shape[0]*r.shape[1],method=k,
                             agree=100*a,accuracy=100*b,nll=c,kl=d,ppl=np.exp(c)))
    return rows
@t.no_grad()
def main(n=24,batch=4,base='reports/native/noise24'):
    t.set_num_threads(1)
    model0=model('llama','cpu')
    f=Path('reports/native/schedule/8-noise-separate-24.npz')
    key=np.load(f);assert int(key['k'])==8
    print('schedule',sha(f),flush=True)
    assert np.array_equal(key['inputs'],synth(model0,'noise',24).numpy())
    table=t.as_tensor(key['table'])
    base=Path(base);base.mkdir(exist_ok=True,parents=True)
    k=8;cut=3;m=model0;collected={};start=time.monotonic()
    sets={lang:ids(m,lang,n,128,offset=32768) for lang in ('test','news')}
    for j in range(0,n,batch):
        for name,ids0 in sets.items():
            inp=ids0[j:j+batch]
            z,_=m.trajectory(inp);gold=m.exit(z[-1])
            v=z[cut]*((k-cut)/(m.L-cut))
            for u in range(cut,k):v=m.step(v,None,u)
            bank=[gold,m.exit(z[k]),m.exit(early(m,z[0],k)),m.exit(v),m.exit(execute(m,z[0],table))]
            arr=readout(m,gold,inp,t.stack(bank),offset=4)
            assert np.isfinite(arr).all()
            collected.setdefault(name,[]).append(arr)
            np.savez_compressed(base/(name+'.npz'),stats=np.concatenate(collected[name],1))
            record(base,summarize(collected))
            print(name,j+len(inp),np.round(arr.astype('d').mean((1,2))[:,2:],4).tolist(),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
