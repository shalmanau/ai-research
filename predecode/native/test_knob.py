"""A scalar assignment versus an independently packed evaluation. Verify exact revert."""
from knob_model import *
from test_cache import tiny
@t.no_grad()
def verify(m,selected,u):
    original,_=m.trajectory(u,8)
    base=original[8]
    combined=[a for op in selected for a in [op]*3]
    modes=['first','other','both']*len(selected)
    X=next(run_arms(m,original[0],combined,8,modes))[1]
    y=next(run_arms(m,original[0],selected,8))[1]
    def delta(a,b):
        rel=float((a-b).norm()/b.norm())
        assert rel<.0002,(rel,a.shape,b.shape)
        errors.append(rel)
    errors=[];labels=[]
    for i,op in enumerate(selected):
        v=share(m)[op.matrix]
        B=v.clone()
        set_value(m,op)
        assert not t.equal(B,v) and int((B!=v).sum())==1
        z,_=m.trajectory(u,8)
        out=z[-1]
        set_value(m,op,True)
        assert t.equal(B,v)
        delta(X[3*i+2],out)
        delta(y[i],out)
        delta(X[3*i,:,0],out[:,0])
        delta(X[3*i+1,:,0],base[:,0])
        top=lambda a:m.unembed(m.exit(a)).argmax(-1)
        labels.extend((top(out)==top(y[i])).flatten().tolist())
    assert t.equal(m.trajectory(u,8)[0][8],base)
    print('restored',len(selected),'checks',len(errors),'max abs normwise relative',max(errors),'next token',sum(labels),len(labels),flush=True)
def dry():
    m=tiny()
    for k,v in m.w.items():m.w[k]=v.bfloat16().float()
    selected=[]
    for key,v in share(m).items():
        a,b=1,3 if v.ndim>1 else -1
        old=float(entry(v,a,b))
        selected.append(Edit(key,a,b,old,bf(old+.8)))
    verify(m,selected,t.randint(0,len(m.E),(3,12)))
if __name__=='__main__':
    t.set_num_threads(1);t.manual_seed(43183)
    if 'real' in sys.argv:
        table=list(csv.DictReader(open('reports/native/knob/scan.csv')))
        m=Llama();u=t.randint(0,128000,(1,7))
        verify(m,list(choose(table,n=3)),u)
    else:dry()
