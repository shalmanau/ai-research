"""A lengthened decoder with lower frequency for precisely one position."""
from timegrid import *
def hold(t0,cut,delay):
    assert delay>=0 and cut>=0
    return min(t0,max(cut,t0-delay))
def stamp(m,states,K,rule,j=0):
    L=m.L;dur=K-L; B=len(states)
    if rule=='freeze':
        idx=[hold(i,j,dur) for i in range(K)]
        assert all(0<=i<L for i in idx)
        return states[:,idx,:]
    if rule.startswith('warp'):
        pad=1 if rule=='warp-last' else 0
        v=t.arange(K,device=states.device,dtype=t.float64)*((L-pad)/(K-pad))
        lo=v.floor().long().clamp(0,L);hi=(lo+1).clamp(0,L)
        return t.lerp(states[:,lo],states[:,hi],(v-lo).float()[None,:,None])
    if rule=='radius':
        y=states[:,j:j+1]*((K-j)/(L-j))
        v=[y]
        for i in range(j,K-1):v.append(m.step(v[-1],None,i))
        h=t.cat([states[:,:j],*v],1);assert h.shape[1]==K
        return h
    if rule=='base':return states[:,:K]
    raise KeyError(rule)
def default(m):
    for j in range(m.L):yield 'freeze',j
    for z in ('warp','warp-last'):yield z,0
    for j in (3,5):
        if j<m.L:yield 'radius',j
def evaluate(m,z,K,ts,items,cap=8):
    n=len(z[0]);f=max(1,cap//n)
    states=t.cat([x[:,:1] for x in z],1)
    for k in range(0,len(items),f):
        cases=items[k:k+f]
        stamps=t.cat([stamp(m,states,K,key,j) for key,j in cases])
        y=z[0].repeat(len(cases),1,1)
        for i in range(K):
            y=m.step(t.cat([stamps[:,i:i+1],y[:,1:]],1),None,i)
            if i+1 in ts:
                for h,(key,j) in zip(y.split(n),cases):
                    yield key,j,i+1,h
def test_rules():
    for k in range(10,21):
        for j in range(10):
            a=[hold(i,j,k-10) for i in range(k)]
            assert set(a)==set(range(10)) and np.isin(np.diff(a),[0,1]).all() and a.count(j)==1+k-10
@t.inference_mode()
def pilot():
    t.set_num_threads(1);test_rules()
    m=model('llama','cpu')
    base=Path('reports/native/freeze-12')
    u=ids(m,'validation',1,48)
    z,_=m.trajectory(u,12)
    rec=Recorder(m,u,m.exit(z[10]),base,'validation',time.monotonic())
    ts=(10,11,12)
    for k in ts:rec.add(z[k],'ref','native',k,-1)
    for tag,i,k,h in evaluate(m,z,12,ts,list(default(m))):
        rec.add(h,tag,str(i),k,i)
    rec.flush()
    for r in rec.rows:
        if r['k']==12 or r['treatment']=='3':
            print(r['method'],r['treatment'],r['k'],np.round([r[q] for q in ['accuracy','nll','kl']],5))
if __name__=='__main__':pilot()
