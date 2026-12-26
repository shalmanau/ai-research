"""Comparison of earlier steps, residual rescaling and delayed correction."""
from dilation import *
import traverse as tr
def boosted(m,z,i,k,eta,mode):
    x=z[i]
    for j in range(i,k):
        if mode=='turn':
            v=m.step(x,None,j)
            x=x+(v-x)*eta
        elif mode=='branch':x=velocity(m,x,t.full_like(x[:,:,:1],eta),False)
        elif mode=='layer':
            for b in (0,2):
                v=x+tr.branch(m,x,b)
                v=v+tr.branch(m,v,b+1)
                x=x+(v-x)*eta
        else:raise KeyError(mode)
    return x
def radiation(m,z,p,k):
    for i in [0,1,2,3,k-1]:
        assert i<k
        for f in [0.5,1.0,1.5]:
            eta=1.+f*(m.L-k)/(k-i)
            for mode in ('turn','branch','layer'):
                yield boosted(m,z,i,k,eta,mode),'boost-'+mode,str(f),i
    for style,c,mode,resolution in tr.cases():
        sched=tr.schedule(m,k,style)
        yield tr.advance(m,z[0],p,sched,c,mode,resolution),'integration',str(style)+'-'+mode+'-'+resolution+'-'+str(c),0
@t.inference_mode()
def dev_policies(dest,m=None,dev='cpu',light=False):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=m or model('llama',dev)
    n,T=(1,24) if light else (6,128)
    u=ids(m,'validation',n,T);z,p=m.trajectory(u);truth=m.exit(z[-1])
    rec=Recorder(m,u,truth,dest,'validation',time.monotonic())
    rec.add(z[-1],'ref','native',m.L,-1)
    for k in ([8] if light else [5,6,7,8,9]):
        rec.add(z[k],'ref','native',k,-1)
        for h,mode,key,i in radiation(m,z,p,k):rec.add(h,mode,key,k,i)
    rec.flush()
    return rec.rows
