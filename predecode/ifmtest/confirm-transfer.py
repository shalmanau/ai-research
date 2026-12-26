"""Frozen 32-bit decision applied to BN code continuation scores. No model loads."""
import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np
import runpy,sys,json,hashlib,csv

HERE=Path(__file__).resolve().parent
MODULE=runpy.run_path(str(HERE/'confirm-stop.py'))
costs=MODULE['COST']
choose=MODULE['choose']
BITS=32
N=25000


def save(name,items):
    with (HERE/f"confirm-transfer-{name}.csv").open("w",encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=items[0]);out.writeheader();out.writerows(items)


def replay(group,idx,prefix,full,p,q,operations):
    # BN metrics are in order [NLL, next token correct, teacher agreement, KL].
    block,single,out=operations
    n=len(p);length=prefix+n-1
    assert prefix>0 and length>=n and n>0
    data=choose(p[None,:,0],q[None,:,0],BITS)
    r=int(data['stop'][0]);last_q=bool(data['favorsQ'][0])
    endpoint=length if last_q else prefix+r-1
    hard=np.where(data['chooseQ'][0,:,None],q,p)
    full_mac=4*block(length)+n*out
    p_mac=3*block(length)+2*single+n*out
    mac=p_mac+block(endpoint)+r*out
    # Compare against a literal per-step probability calculation.
    s=0.;committed=False;loss=0.;via_q=False;output_calls=0
    for j in range(n):
        if committed:
            loss+=q[j,0] if via_q else p[j,0]
        else:
            assert bool(data['chooseQ'][0,j])==(s>0.)
            output_calls+=1
            loss+=np.logaddexp(0.,s)-np.logaddexp(-p[j,0],s-q[j,0])
            s+=p[j,0]-q[j,0]
            if abs(s)>=BITS*np.log(2.):
                committed=True;via_q=s>0.
    assert output_calls==r and abs(loss-data['mix'].sum())<1.e-7
    return dict(group=group,index=idx,prefix=prefix,count=n,predicted=r,kept_P=int(r<n and not last_q),
        kept_Q=int(r<n and last_q),switched=int(data['flip'][0]),ambiguous=int(data['early'][0]!=data['late'][0]),
        full_nll=full[:,0].sum(),P_nll=p[:,0].sum(),Q_nll=q[:,0].sum(),mix_nll=loss,
        always_mix=data['unrestricted'][0],hard_nll=hard[:,0].sum(),full_hits=full[:,1].sum(),
        P_hits=p[:,1].sum(),Q_hits=q[:,1].sum(),hard_hits=hard[:,1].sum(),hard_kl=hard[:,3].sum(),
        full_calls=4*length,calls=3*length+2+endpoint,full_mac=full_mac,P_mac=p_mac,mac=mac)


def calc(rows,rng):
    group=rows[0]['group']
    keys=[key for key in rows[0] if key not in ('group','index')]
    values=np.array([[r[k] for k in keys] for r in rows],dtype='d')
    n=len(values)
    def score(data):
        d=dict(zip(keys,data.T))
        t=d['count']
        alpha=np.clip((d['mac']-d['P_mac'])/(d['full_mac']-d['P_mac']),0.,1.)
        rand=(1.-alpha)*d['P_nll']+alpha*d['full_nll']
        return dict(nll_gap=(d['mix_nll']-d['full_nll'])/t,saved_mac=1.-d['mac']/d['full_mac'],
           gain_random_mac=(rand-d['mix_nll'])/t,saved_calls=1.-d['calls']/d['full_calls'],
           P_nll=d['P_nll']/t,Q_nll=d['Q_nll']/t,teacher_nll=d['full_nll']/t,
           mix_nll=d['mix_nll']/t,always_mix=d['always_mix']/t,hard_nll=d['hard_nll']/t,
           teacher_acc=100.*d['full_hits']/t,P_acc=100.*d['P_hits']/t,Q_acc=100.*d['Q_hits']/t,
           hard_acc=100.*d['hard_hits']/t,hard_kl=d['hard_kl']/t,prob_full=alpha,random_nll=rand/t)
    base=score(values.sum(0))
    observed=dict(group=group,docs=n,tokens=int(values[:,keys.index('count')].sum()),
          **{key:int(values[:,keys.index(key)].sum()) for key in ('kept_P','kept_Q','switched','ambiguous')},**base)
    observed['pass_point']=int(base['nll_gap']<=.25 and base['saved_mac']>=.05 and base['gain_random_mac']>0.)
    chunks=[]
    for _ in range(N//500):
        draws=rng.multinomial(n,[1/n]*n,500)
        chunks.append(draws@values)
    bootstrap=score(np.concatenate(chunks))
    intervals=[]
    for key,point in base.items():
        low6,low,high,high6=np.quantile(bootstrap[key],[.025/6,.025,.975,1.-.025/6])
        intervals.append(dict(group=group,metric=key,mean=point,lo=low,hi=high,lo6=low6,hi6=high6))
    return observed,intervals


def unit(ops):
    rng=np.random.default_rng(2160)
    rows=[]
    for idx in range(50):
        n=int(rng.integers(1,151));prefix=int(rng.integers(5,99))
        x=rng.random((3,n,4));x[:,:,0]*=4.
        x[:,:,1:3]=np.round(x[:,:,1:3])
        x[1+idx%2,:,0]+=3.
        rows.append(replay('synthetic',idx,prefix,*x,ops))
    a,b=calc(rows,rng)
    assert a['kept_P'] and a['kept_Q'] and a['tokens']>0
    print('50 unequal-length synthetic items passed',flush=True)


def main(root,ops):
    contract=json.loads((HERE.parent/'reports/native/ourdata/contract.json').read_text())
    manifest=json.loads((root/'bn-files.json').read_text())
    plan=json.loads((root/'bn-check.json').read_text())['inputs']
    assert hashlib.sha256((root/'bn-check.json').read_bytes()).hexdigest()==manifest['bn-check.json']
    rng=np.random.default_rng(731163)
    docs=[];metrics=[];intervals=[]
    for key in ('mbpp','human'):
        assert plan[key]==contract[key]
        file=root/(key+'-0.npz')
        assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest[file.name]
        with np.load(file,allow_pickle=False) as ff: d={k:ff[k] for k in ff.files}
        size=contract[key]['count'];prefix=d['prefix'].astype(int);m=d['length'].astype(int)
        assert np.all(prefix>0) and np.all(m>0)
        assert len(set(d['group']))==len(set(d['index']))==len(prefix)==size
        assert np.array_equal(np.sort(d['index']),np.arange(size)) and (d['choice']==0).all() and (d['target']==0).all()
        assert (prefix+m).sum()==contract[key]['tokens'] and m.sum()==contract[key]['positions']
        labels=d['methods'].tolist();t=d['token'].astype('d')
        assert t.shape==(len(labels),m.sum(),4) and np.isfinite(t).all() and np.isin(t[:,:,1:3],[0,1]).all()
        offsets=np.r_[0,np.cumsum(m)]
        summed=np.add.reduceat(t,offsets[:-1],axis=1).transpose(1,0,2)
        assert np.allclose(summed,d['metrics'][:,:,:4],rtol=1.e-8,atol=1.e-8)
        arms=t[[labels.index(k) for k in ('full','H2','H2at4')]]
        assert (arms[0,:,2]==1).all() and np.max(np.abs(arms[0,:,3]))<.0001
        rows=[]
        for i,j in enumerate(d['index']):
            rows.append(replay(key,int(j),int(prefix[i]),*arms[:,offsets[i]:offsets[i+1]],ops))
        result,ci=calc(rows,rng)
        docs.extend(rows);metrics.append(result);intervals.extend(ci)
        print(key,result,flush=True)
    save('means',metrics);save('items',docs);save('intervals',intervals)


if __name__=="__main__":
    ops=costs(dict(model_dim=1536,head_dim=64,num_kv_heads=6,ffn_hidden_dim=4352,num_layers=28,vocab_size=250624))
    unit(ops)
    if len(sys.argv)>1:main(Path(sys.argv[1]),ops)
