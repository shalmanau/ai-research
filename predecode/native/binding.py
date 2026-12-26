"""An exhaustive two-role intervention with balanced name marginals and counterfactual queries."""
import hashlib
from knob_curve import dial
from knob_model import Llama,t,np,F,set_value,Path,time,json,sys
N1='Max Jack Leo Tom Lucy Sam Anna Kate John Peter Mary Bob Jane Mike James Alex Lily David Oliver Alice Henry Molly Sarah Charlie Mark Chris Rose Ben'.split()
A1='dog cat friend brother sister horse teacher son daughter bird neighbor father'.split()
N2='George Bill Susan Robert Michael Fred Amy Jim Carl Daniel Nathan Paul Karen Joe Harry Jake Luna Tony Luke Eve Tim Victor Grace Kevin Frank Claire Judy Bruce'.split()
A2='driver professor rabbit cousin coach boss doctor nurse lawyer client student puppy'.split()
SOLO=[
 'My {r} is called {u}. The name of my {r} is',
 'Yesterday I met the {r}, whose name is {u}. The name of the {r} is',
 'I have a {r} named {u}. Everyone calls my {r}',
 'Here is my {r}. The name is {u}. My {r} is called']
DUAL=[
 'My {r} is named {u}. My {s} is named {v}. The name of my {a} is',
 'The name of the {r} is {u} and the name of the {s} is {v}. The {a} is called',
 '{rc} = {u}\n{sc} = {v}\n{ac} =',
 'On Monday I met the {r}, {u}. On Tuesday I met the {s}, {v}. The name of the {a} is']
def inputs(tok):
    def enc(txt):return tok.encode(txt,add_special_tokens=False).ids
    def ix(v):
        [j]=enc(' '+v)
        assert tok.decode([j])==' '+v
        return j
    names=[[ix(v) for v in group] for group in (N1,N2)]
    assert len(set(N1+N2))==56 and len(set(A1+A2))==len(set(ix(s) for s in A1+A2))==24
    rows=[]
    for group,(people,roles) in enumerate([(N1,A1),(N2,A2)]):
        for i,r in enumerate(roles):
            s=roles[(i+5)%len(roles)]
            for j,u in enumerate(people):
                p=(j+14)%len(people);v=people[p]
                def add(tpl,h,f,kind):
                    a=[r,s][h]
                    text=tpl.format(r=r,s=s,u=u,v=v,a=a,rc=r.capitalize(),sc=s.capitalize(),ac=a.capitalize())
                    seq=enc(text);which=[j,p][h];goal=names[group][which]
                    assert enc(text+' '+people[which])==seq+[goal] and seq.count(goal)==1
                    assert (kind!='dual' or seq.count(names[group][[p,j][h]])==1)
                    rows.append(dict(group=group,role=i,name=j,query=h,frame=f,kind=kind,idx=which,
                                goal=goal,alt=names[group][[p,j][h]],n=len(seq),ids=seq))
                if group==0:
                    add('The name of my {r} is {u}. My {r} is called',0,0,'demo')
                else:
                    for f,tpl in enumerate(SOLO):add(tpl,0,f,'single')
                    for f,tpl in enumerate(DUAL):
                        for h in range(2):add(tpl,h,f,'dual')
    assert len({tuple(v['ids']) for v in rows})==len(rows)==4368
    for kind in ['demo','single','dual']:
        selected=[v for v in rows if v['kind']==kind]
        assert np.ptp(np.bincount([v['idx'] for v in selected]))==0
    return rows,names

def tensors(rows,dev):
    u=t.zeros(len(rows),max(r['n'] for r in rows),device=dev,dtype=t.long)
    for i,r in enumerate(rows):u[i,:r['n']]=t.as_tensor(r['ids'],device=dev)
    return u

def early(m,z,k):
    x=t.cat((z[10-k][:,:1],z[0][:,1:]),1)
    for i in range(k):x=m.step(x,None,i)
    return x
def representations(m,rows):
    u=tensors(rows,m.dev)
    ids=t.arange(len(u),device=m.dev);ix=t.tensor([r['n']-1 for r in rows],device=m.dev)
    z,_=m.trajectory(u,12)
    def take(h):return m.exit(h[ids,ix])
    out={'raw@'+str(k):take(z[k]) for k in range(6,13)}
    for k in (7,8):out['early@'+str(k)]=take(early(m,z,k))
    for label,v,low in [('az',-24.,6),('feedback',-19.375,6),('delay',12.,8)]:
        op=dial(v);set_value(m,op)
        try:
            path,_=m.trajectory(u,low+4)
            for k in range(low,low+5):out[label+'@'+str(k)]=take(path[k])
        finally:set_value(m,op,True)
    return out

def evaluate(m,rows,bank):
    feats=representations(m,rows)
    targets=t.tensor([r['goal'] for r in rows],device=m.dev)
    choices=t.tensor([bank[r['group']] for r in rows],device=m.dev)
    assert t.all(choices[t.arange(len(rows),device=m.dev),t.tensor([r['idx'] for r in rows],device=m.dev)]==targets)
    ref=m.unembed(feats['raw@10']).log_softmax(-1);p=ref.exp()
    results=[]
    for key,H in feats.items():
        scores=m.unembed(H);ll=scores.log_softmax(-1)
        assert scores.shape==(len(rows),128256)
        pos=scores.gather(1,targets[:,None])
        best=scores.argmax(-1)
        rank=(scores>pos).sum(-1)+1
        val=t.stack([best.float(),rank.float(),-ll.gather(1,targets[:,None]).squeeze(1),(p*(ref-ll)).sum(-1),
                     ll.max(-1).values,ref.argmax(-1).float()],-1)
        results.append(t.cat([val,scores.gather(1,choices)],-1))
    a=t.stack(results).cpu().numpy()
    assert np.isfinite(a).all() and (a[:,:,3]>-2.e-5).all()
    return list(feats),a
def serialized(r):return json.dumps(r,sort_keys=True,separators=(',',':')).encode()
@t.inference_mode()
def run(dest,dev='cpu',quick=False):
    m=Llama(dev);start=time.monotonic()
    rows,names=inputs(m.tok)
    B=4 if quick else 32
    if quick:rows=[rows[j] for j in (0,340,341,342)]
    indices=np.argsort(np.array([r['n'] for r in rows]),kind='stable')
    data=serialized(dict(names=names,rows=rows))
    (dest/'bindings.json').write_bytes(data)
    print('start',len(rows),hashlib.sha256(data).hexdigest(),flush=True)
    total=len(rows)
    for i in range(0,total,B):
        idx=indices[i:i+B]
        methods,vals=evaluate(m,[rows[k] for k in idx],names)
        if i==0:
            labs=methods
            stats=np.full((len(labs),total,34),np.nan,dtype='f')
        assert methods==labs
        stats[:,idx]=vals
        if i%(B*8)==0 or i+B>=total:
            np.savez_compressed(dest/'scored.npz',stats=stats,methods=labs)
            print('scored',min(i+B,total),len(labs),round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(stats).all()
if __name__=='__main__':
    from tokenizers import Tokenizer
    from source import get
    rows,names=inputs(Tokenizer.from_file(str(get('llama','tokenizer.json'))))
    print(len(rows),min(v['n'] for v in rows),max(v['n'] for v in rows),hashlib.sha256(serialized(dict(names=names,rows=rows))).hexdigest())
