"""Use spare rounding choices for a zero-offset model and rescale underflowing gains."""
from pathlib import Path
import numpy as np
from affine_update import normalize
from affine_adjust import brackets,interval,adjust
from affine_rotation import representations,get,TAGS
import sys,time
OUT=Path('results/affine_edge')
OUT.mkdir(exist_ok=True,parents=True)

def scales(g):
    ratio=abs(g)/np.median(abs(g))
    return np.where(ratio<2**-12,ratio,1.)

def projection(g,b,fmt):
    B=float((1./g)@b)
    if B!=0.:return B
    return np.sqrt(len(g))*(2.**-10 if fmt=='fp16' else 1./127.)/2.

def package(x,fmt,g,b,r,weights,C,style):
    # The writer sees pre-normalization radii only for the 'actual' variant.
    X=x/weights;w=(1./g)*weights
    edges=brackets(X,fmt)
    lo,hi,near,scale=edges
    offset=(C/r-X@w) if style=='actual' else np.zeros(len(x))
    q=near;extra={}
    if style!='nearest':
        q,bound,excess=interval(X,w,edges,offset)
        q,path=adjust(X,w,edges,q,offset)
        err=abs((X-q)@w+offset)
        extra=dict(bound=bound,excess=excess,remain=err)
        assert np.all(err<=bound+1.e-12*np.maximum(1.,abs(X-q)@abs(w)))
    assert np.all((q==lo)|(q==hi))
    if fmt=='fp16':
        payload=q.astype('<f2');z=payload.astype('d')
        n=payload.nbytes
    else:
        d=scale.astype('d')[:,None]
        payload=np.rint(q/d).astype('i1');z=payload.astype('d')*d
        n=payload.nbytes+scale.nbytes
    assert np.array_equal(q,z) and n%len(x)==0
    assert n//len(x)==(2*len(g) if fmt=='fp16' else len(g)+4)
    return z*weights,dict(extra,changed=(q!=near).sum(1).astype('i2'),bytes=n//len(x))

def recover_unit(q,g,b,C,new_g,new_b):
    w=1./g;B=float(w@b)
    h=q@w/C
    shift=new_b-new_g*(b/g+(C-B)/len(g))
    return normalize((q/g)*new_g+h[:,None]*shift)

def encode(x,g,b,r,fmt):
    """For otherwise challenging models. Return numbers in the storage basis for F16 or I8."""
    x=np.asarray(x,dtype='d');g=np.asarray(g,dtype='d');b=np.asarray(b,dtype='d')
    r=np.asarray(r,dtype='d')
    if x.ndim!=2 or g.ndim!=1 or g.shape!=b.shape or np.any(g==0) or x.shape[1]!=len(g) or r.shape!=(len(x),) or np.any(r<=0.) or not all(np.isfinite(z).all() for z in (x,g,b,r)):
        raise ValueError('Expected finite unit rows, positive radii and nonzero gains')
    s=scales(g);C=projection(g,b,fmt)
    q=package(x,fmt,g,b,r,s,C,'actual')[0]/s
    if fmt=='fp16':return q.astype('<f2')
    d=brackets(x/s,fmt)[3]
    return np.rint(q/d.astype('d')[:,None]).astype('i1'),d

def candidates(g,b,fmt):
    s=scales(g);C=projection(g,b,fmt)
    if not ((1./g)@b):
        for label,f in [('low',1./16),('large',4.),('extreme',16.)]:
            yield label,s,C*f,'actual'
    if np.any(s!=1):
        for suffix,style in [('near','nearest'),('measured','measured'),('actual','actual')]:
            yield 'raw_'+suffix,np.ones_like(s),C,style
            if style!='actual':yield 'scaled_'+suffix,s,C,style
    yield 'fixed',s,C,'actual'

def nearest(left,right):
    return (left@right.T).argmax(1).astype('i2')

def test_case(tag,x,r,info,targets):
    path=OUT/(tag+'.npz')
    if path.exists():return
    start=time.process_time();g=info['gain'];b=info['bias'];w=1./g
    bank=256;ev=slice(bank,None)
    a=dict(ids=info['ids'],radius=r,gain=g,bias=b,B=float(w@b),source_sha=info['source_sha'])
    ref=x[ev]@x[:bank].T
    a['old_reference']=ref.argmax(1).astype('i2')
    for test,(t,_,_) in targets.items():a[test+'_reference']=nearest(t[ev],t[:bank])
    for fmt in ['fp16','int8']:
        for name,s,C,method in candidates(g,b,fmt):
            k=fmt+'_'+name
            print(tag,k,round(time.process_time()-start,1),flush=True)
            q,d=package(x,fmt,g,b,r,s,C,method)
            if name=='fixed':
                chunk=encode(x[:13],g,b,r[:13],fmt)
                coded=chunk.astype('d') if fmt=='fp16' else chunk[0].astype('d')*chunk[1].astype('d')[:,None]
                # Different BLAS end blocks can cause tiny tie changes. Quantized rows must agree here.
                assert np.array_equal(q[:13],coded*s)
            val=q@w/C
            decoded=recover_unit(q,g,b,C,g,b)
            d.update(C=C,scaled=(s!=1).sum(),h=val,
                     input_l2=np.linalg.norm(q-x,axis=1).astype('f'),
                     storage_l2=np.linalg.norm(q/s-x,axis=1).astype('f'))
            for old,arr in [('raw',q/s),('plain',q),('decoded',decoded)]:
                sim=arr[ev]@arr[:bank].T
                d[old+'_neighbor']=sim.argmax(1).astype('i2')
                d[old+'_dot']=np.max(abs(ref-sim),axis=1).astype('f')
            for test,(t,gn,bn) in targets.items():
                new=recover_unit(q,g,b,C,gn,bn)
                d[test+'_l2']=np.linalg.norm(new[ev]-t[ev],axis=1).astype('f')
                d[test+'_neighbor']=nearest(new[ev],t[:bank])
                d[test+'_both']=nearest(new[ev],new[:bank])
            a.update({k+'_'+key:v for key,v in d.items()})
    tmp=OUT/(tag+'.partial.npz')
    np.savez_compressed(tmp,**a);tmp.replace(path)

def run():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for tag in TAGS+('mini6',):
        if len(sys.argv)>1 and tag not in sys.argv[1:]:continue
        if (OUT/(tag+'.npz')).exists():continue
        if tag=='mini6':
            from affine_external import real_model
            x,raw,strip,info=real_model('en')
            ext=get(Path('results/affine_external/en.npz'))
            assert info['source_sha']==ext['source_sha']
            targets={}
        else:
            info=get(Path('results/affine')/(tag+'.npz'))
            raw,x,pre,strip,donor=representations(tag,info)
            info['ids']=np.r_[info['bank'],info['queries']]
            targets=dict(donor=(donor,info['donor_gain'],info['donor_bias']))
        g=info['gain']
        targets['strip']=(strip,np.ones_like(g),np.zeros_like(g))
        test_case(tag,x,np.linalg.norm(raw,axis=1),info,targets)
if __name__=='__main__':run()
