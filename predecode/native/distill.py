"""Does a short completely uniform token sample identify a useful reduced loop schedule?"""
from schedule_fit import *
from scheduler_controls import primary,taps
from ytext import loopnet,Recorder
import gc,traceback,shutil

def configuration(tag):
    return {'llama':([8,6,9,7,5],3),'lee':([6,4,7],2),'2_2x9_0':([7,5,8],2),
            '4x5':([4,3],1),'1_2x9_1':([7,5],2),'1_1x19_0':([15,10],4),
            '0_1x19_1':([15,10],4)}[tag]
def variations(m,k,cut,compact=False):
    for mode in ('shared','separate','turn','layer','global','first','rest','second','token','att-mlp'):
        if compact and mode not in ('shared','separate','turn','first','rest'):continue
        yield 'noise',mode,64,12348
    for kind in ('train','one','repeated'):
        for mode in ('separate','shared'):
            if compact and kind=='repeated':continue
            yield kind,mode,64,12348
    if compact:return
    for T in (2,4,8,16,24,128):
        yield 'noise','separate',T,421
    for seed in [5237,7323,9724,45908]:
        yield 'noise','separate',64,seed
    yield 'noise','shared',1,12348
    yield 'one','shared',1,12348
def train_list(m,k,cut,base,configs,maxiter=48):
    base=Path(base);base.mkdir(exist_ok=True,parents=True)
    records={};errors=[]
    for kind,mode,T,seed in configs:
        title=f'{kind}-{mode}-{T}-{seed}'
        file=base/(str(k)+'-'+title+'.npz')
        try:
            u=synth(m,kind,T,seed)
            out=fit_case(m,k,u,mode=mode,cut=cut,maxiter=maxiter,show=False,output=file)
            records[title]=(mode,out)
        except Exception as e:
            traceback.print_exc()
            errors.append((k,title,repr(e)))
    if errors:(base/f'{k}-errors.json').write_text(json.dumps(errors,indent=2))
    return records
@t.no_grad()
def validate(m,z,k,cut,fits):
    yield from primary(m,z,k,cut)
    for name,(mode,table) in fits.items():
        h=execute(m,z[0],table,1 if mode=='second' else 0,mode)
        yield name,m.exit(h)
    key='noise-separate-64-12348'
    if key in fits:
        mode,A=fits[key]
        for tag,w in [('reverse',A.flip(0)),('other-order',A[:,t.arange(len(A[0])-1,-1,-1)]),
                     ('exchange',A.flip(2)),('first-only',t.stack([A[:,:,0],t.ones_like(A[:,:,0])],-1)),
                     ('others-only',t.stack([t.ones_like(A[:,:,1]),A[:,:,1]],-1)),
                     ('same-regular',A[:,:,1:].expand_as(A)),('same-first',A[:,:,:1].expand_as(A))]:
            yield tag,m.exit(execute(m,z[0],w))
        yield 'replace-position',m.exit(execute(m,z[0],A,1))
@t.no_grad()
def check(m,k=3):
    u=ids(m,'noise',3,29)
    z,_=m.trajectory(u,k)
    v=t.ones(k,2*m.core,2,device=m.dev)
    for mode in ('turn','layer','shared','separate'):
        h=execute(m,z[0],v,0,mode)
        err=float((h-z[-1]).norm()/z[-1].norm())
        print('formula',m.tag,mode,err,flush=True)
        assert err<1.e-4
    for kind in ('prefix','single'):
        f=taps(m,z[0],k,kind)
        e=taps(m,z[0][:,:15],k,kind)
        err=float((f[:,:15]-e).norm()/e.norm())
        print('prefix',m.tag,kind,err,flush=True)
        assert err<.001
    # Compare one last-position-specific controller on a masked and a truncated sequence.
    lengths=t.tensor([17,26,29],device=m.dev)
    hf=taps(m,z[0],k,'last',sizes=lengths)
    for i,T in enumerate(lengths.tolist()):
        he=taps(m,z[0][i:i+1,:T],k,'last')
        err=float((hf[i,:T]-he[0]).norm()/he.norm())
        assert err<.001,err
def run_one(tag,dest,dev='cpu',quick=False):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=loopnet(tag,dev)
    dest=Path(dest)
    ks,cut=configuration(tag)
    dest.mkdir(exist_ok=True,parents=True)
    check(m)
    tic=time.monotonic()
    u=ids(m,'validation',8 if not quick else 1,128 if not quick else 25)
    with t.no_grad():
        z,_=m.trajectory(u);truth=m.exit(z[-1])
        rec=Recorder(m,u,truth,dest/'scores','validation',tic)
        rec.add(truth,'full','full',m.L,-1,final=True)
    for k in ks[:1] if quick else ks:
        print('schedule',tag,k,dev,flush=True)
        full=tag in ('llama','lee') and k in ks[:2]
        configs=list(variations(m,k,cut,compact=not full))
        fits=train_list(m,k,cut,dest/'schedule',configs if not quick else configs[:2],maxiter=48 if not quick else 3)
        with t.no_grad():
            for name,h in validate(m,z,k,cut,fits):
                rec.add(h,'calibrated' if name in fits else 'control',name,k,cut,final=True)
        rec.flush()
        print('completed',tag,k,len(fits),len(rec.rows),round(time.monotonic()-tic,1),flush=True)
    return rec.rows

def stage(out,tag,dev):
    folder=Path('jobs')/('distill-'+tag);folder.mkdir(parents=True,exist_ok=True)
    try:run_one(tag,folder,dev)
    except Exception as e:
        traceback.print_exc();(folder/'error.txt').write_text(repr(e))
    shutil.make_archive(str(out/('distill-'+tag)),'zip',str(folder))
    gc.collect()
    if 'cuda' in dev:t.cuda.empty_cache()
if __name__=='__main__':
    t.set_num_threads(1);run_one('lee','reports/native/distill-smoke',quick=True)
