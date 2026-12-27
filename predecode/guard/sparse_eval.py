"""Wilful lossy disclosure of the draft only. The target distribution and its tape are fixed."""
from guard.race_eval import read,save,steps,samples,mean_diff,reduction,constant
from guard.race_sparse import LIMITS,LEVELS
import numpy as np,sys
def replay(rows,key,slot,budget=8):
    tree=constant()['risk1/3'][:budget]
    lengths=np.array([r['n'] for r in rows])
    rec=[];ranks=[];archive=[]
    for r in rows:
        dense=bytes(r['r'])
        k=slot
        if key=='full':
            rank=dense
            d=np.array(r['tv'])
            b=np.ones_like(d);m=1-d
            count=np.full(d.shape,r['dim'])
        else:
            d=np.array(r['tv'])
            ar=np.asarray([t[k] for t in r[key]])
            b,m=ar[:,0],ar[:,1]
            rank=bytes(ar[:,2].astype(int).tolist())
            count=np.full(d.shape,LIMITS[k]) if key=='cut' else np.asarray(r['counts'])[:,k]
            assert ((m<=1-d+1e-8)&(m<=b+1e-8)&(m>=b-d-1e-8)).all()
            assert all(y==65 or y<=x for x,y in zip(dense,rank))
        a=np.array(list(dense));z=np.array(list(rank))
        p,l=steps(dense,tree);s,h=steps(rank,tree)
        assert not l and not h
        rec.append([p[-1],s[-1],int(np.max(np.asarray(s)-p)),sum(x!=y for x,y in zip(p,s)),
                    len(rank),sum(count),np.sum(count==256)])
        archive.append(np.column_stack((d,b,m)))
        ranks.append((a,z))
    paths=np.asarray(rec)
    ix=samples(rows)
    avg=np.vstack(archive)
    tv,mass,shared=avg.T
    total=lengths.sum();wires=paths[:,5].sum()/total
    calls,gap,unfair=paths[:,1].sum(),(paths[:,1]-paths[:,0]).max(),sum(paths[:,2]>0)
    # Dense FP32 versus a raw uint32 ID and a raw FP32 value for each retained item.
    # Count field of up to 256 fits a 16-bit unsigned integer (for variable lengths).
    packet=8*wires+2*(key=='mass') if key!='full' else 4*wires
    tree_gain,tree_lo,tree_hi=reduction(paths[:,1],paths[:,0],ix)
    out=[]
    for k in (1,2,4,8,16,32):
        pairs=np.array([[sum(x<=k),sum(y<=k),sum((x<=k)&(y>k)),sum((x>k)&(y<=k))]
                         for x,y in ranks])
        hits_full,hits,broken,fixed=pairs.sum(0)
        gain,lo,hi=mean_diff(pairs[:,1],pairs[:,0],lengths,ix)
        out.append(dict(K=k,n=len(rows),tokens=total,fields=wires,payload=packet,compression=rows[0]['dim']*4/packet,
                 at_limit=paths[:,6].sum(),b=mass.mean(),overlap=shared.mean(),
                 bound_mean=(np.maximum(0,mass-tv)*(1-(tv/(1+tv))**k)).mean(),
                 bound_overlap=(shared*(1-(tv/(1+tv))**k)).mean(),
                 hits_full=hits_full,hits=hits,broken=broken,fixed=fixed,rate=hits/total,
                 change=gain,lo=lo,hi=hi,calls8=calls,full_calls8=paths[:,0].sum(),
                 gain8=tree_gain,lo8=tree_lo,hi8=tree_hi,max_extra=gap,prefix_losses=unfair))
    return out
def main(path,label='cl'):
    meta,rows,a=read(path);combined=[]
    for r in rows:
        r['dim']=meta['dim']
        assert len(r['cut'])==r['n']==len(r['mass'])==len(r['counts'])
        for q in r['cut']:
            assert len(q)==len(LIMITS)
            assert all(l[0]<=h[0]+1e-10 and l[1]<=h[1]+1e-10 for l,h in zip(q,q[1:]))
    for key,vals in [('full',['vocab']),('cut',LIMITS),('mass',LEVELS)]:
        for i,v in enumerate(vals):
            items=replay(rows,key,i)
            combined.extend(dict(kind=key,parameter=v,**z) for z in items)
            z=items[2]
            print(key,v,'hits',z['hits'],'of',z['tokens'],'delta [%.4f, %.4f, %.4f]'%(z['lo'],z['change'],z['hi']),
                  'broken',z['broken'],'fixed',z['fixed'],'compression %.2f'%z['compression'],'calls',z['calls8'])
    save(label+'-'+meta['pair'],combined)
if __name__=='__main__':main(*sys.argv[1:])
