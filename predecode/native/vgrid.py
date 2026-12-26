"""Validation grid measuring pass substitution on a fixed-loop decoder.

Every fitted method sees WikiText-2 train sequences only, or iid uniform IDs.
No future target-token activations are used by any fitted estimator.
"""
from timegrid import *
def recipes(k,i,train):
    if train=='noise':
        return [(key,'fixed') for key in ['bias','variance','vel','linear','affine-g','affine','path']]
    if train!='train':raise ValueError(train)
    out=[(key,'fixed') for key in ['same','bias','variance','channels','linear','linear-g','vel','vel-g','affine','affine-g','path','path-g','ridge','repeat']]
    out.extend((key,form) for key in ['same','bias','affine-g','path'] for form in ['common','untouched'] if not (key=='same' and form=='untouched'))
    if i>=k-1:
        out.extend((key,'fixed') for key in ['top1','top8','top64','direction','length','negative','shuffled','cd0.75'])
    return out
@t.inference_mode()
def dev_v(dest,m=None,dev='cpu',light=False):
    if 'cuda' in str(dev):t.cuda.set_device(dev)
    m=m or model('llama',dev)
    n=1 if light else 6
    nc=1 if light else 16
    T=16 if light else 128
    u=ids(m,'validation',n,T)
    z,p=m.trajectory(u);assert len(z)==m.L+1
    goal=m.exit(z[-1])
    q=Recorder(m,u,goal,dest,'validation',time.monotonic())
    qs=[5] if light else [5,7,8,9]
    for k in qs+[m.L]:q.add(z[k],'ref','native',k,-1)
    q.flush()
    for train in ['train','noise']:
        train_z,_=trace(m,ids(m,train,nc,T))
        for k in qs:
            for i in ([k] if light else range(2,k+1)):
                todo=recipes(k,i,train)
                for s in range(0,len(todo),4):
                    for row,h in screen(m,train_z,z,p,k,i,todo[s:s+4],bs=8):
                        q.add(h,train+'-'+row['mode'],row['first'],k,i)
            q.flush()
    return q.rows
if __name__=='__main__':
    t.set_num_threads(1)
    dev_v('reports/native/vsmoke',light=True)
