"""M and N across fixed model revisions. Only compact measurements leave a job."""
import sys,os,shutil,tempfile,hashlib,time,csv,json
from pathlib import Path
from performance import *
from threadpoolctl import threadpool_limits

def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()
def segments(m,key,n):
    return encoded(m,key,n).cpu().numpy()
def input_manifest(m,cal,testing,n,nq,dest):
    stats=[];allz={k:segments(m,k,n if k in cal else nq) for k in cal+testing}
    grams={}
    for k,u in allz.items():
        z=u.reshape(-1)
        grams[k]={i:set(map(bytes,np.lib.stride_tricks.sliding_window_view(z,i))) for i in (8,16,32,128)}
    for k,u in allz.items():
        for h in allz:
            if k==h:continue
            stats.append(dict(model=m.tag,dataset=k,sha256=digest(u),tokens=u.size,
                compare=h,**{'common_'+str(i):len(v & grams[h][i]) for i,v in grams[k].items()}))
    with open(dest/(m.tag+'-input.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
    return stats
@t.inference_mode()
def one(tag,dest,n=48,nq=48,langs=('news','sber'),test=('test','x-ru'),bs=6,teacher=None,smoke=False,device='cpu',extra=False):
    import gc
    dest=Path(dest).absolute()
    dest.mkdir(exist_ok=True,parents=True)
    tagcode=tag+('-via-'+teacher if teacher else '')
    if teacher is not None:
        m=reader.Decoder(teacher,device)
        k=m.L//2
        scan(m,'wiki',[k],n,bs=bs)
        del m;gc.collect()
        if 'cuda' in device:t.cuda.empty_cache()
    m=reader.Decoder(tag,device)
    k=m.L//2
    if not smoke:input_manifest(m,['wiki',*langs],list(test),n,nq,dest)
    if teacher is None:scan(m,'wiki',[k],n,bs=bs)
    for lang in langs:scan(m,lang,[k],n,bs=bs)
    signatures={};p0=None
    for lang in langs:
        with threadpool_limits(limits=1,user_api='blas'):
            label=ad.run(tag,lang,k,n,713424,4,'frame',other=teacher,dest=dest)
        p,q,sols=ad.loadmap(label)
        if extra:
            import recover
            with threadpool_limits(limits=1,user_api='blas'):
                stem,row=recover.fit(tag,k,lang,n,teacher=teacher,dest=dest)
            pp,qq,solutions=ad.loadmap(stem)
            assert np.array_equal(p,pp) and np.array_equal(q,qq)
            recover.write([row],stem+'.csv')
            signatures[lang+'-cascade']=solutions['cascade']
        if p0 is None:
            p0=p;q0=q
        else:assert np.array_equal(p0,p) and np.array_equal(q0,q)
        for method in ('pca_signs','oracle_pca','polar','refine','oracle_polar'):
            signatures[lang+'-'+method]=sols[method]
    lbl=str(dest/(tagcode+'-combined'))
    ad.save(p0,q0,signatures,lbl)
    for text in test:
        evaluate(m,k,lbl,text,nq,['broken',*signatures,'oracle'],str(dest/('measured-'+tagcode+'-'+text)),bs=bs,chunk=128)
    del m;gc.collect()
    if 'cuda' in device:t.cuda.empty_cache()
def job(tag,dest,smoke=False,teacher=None):
    reader.dtype=t.float32
    print('runtime', t.__version__,t.cuda.is_available(),np.__version__,flush=True)
    t.set_num_threads(3 if not smoke else 1)
    if t.cuda.is_available():
        t.backends.cuda.matmul.allow_tf32=False
    kwargs={'n':3,'nq':1,'langs':('news',),'test':('valid',),'bs':1} if smoke else {}
    one(tag,dest,teacher=teacher,smoke=smoke,device='cuda:0' if t.cuda.is_available() else 'cpu',**kwargs)
if __name__=='__main__':job(sys.argv[1],sys.argv[2],bool(os.getenv('SMOKE')),sys.argv[3] if len(sys.argv)>3 else None)
