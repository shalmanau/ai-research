"""BC. Inference with one *static* model scalar. No masks or time information in edited calls."""
from knob_model import Edit,set_value,as_edit,Llama,t,np,Path,time
from dose import sweep,expand,actual
from assess import one_task,Entry,measure_batch,examples
from longtexts import examples as long_examples,digest
from distant import pack,record
from contextlib import contextmanager
import json,traceback,gc
@contextmanager
def value(m,op):
    set_value(m,op)
    try:yield
    finally:set_value(m,op,True)
def invoke(m,x,k):
    for i in range(k):
        x=m.step(x,None,i)
    return x
class Treatments:
    def __init__(self,m,base='signals'):
        root=Path(base)
        plan=json.loads((root/'frozen.json').read_text())
        self.plan={k:as_edit(v) for k,v in plan.items()}
        assert list(self.plan)==['az','feedback','radial']
        assert self.plan['az']==Edit('0.mlp.up_proj',3051,762,.49609375,-24.)
        assert self.plan['feedback'].after==-19.375 and self.plan['feedback'].address==self.plan['az'].address
        assert self.plan['radial']==Edit('0.mlp.up_proj',3051,1240,-.291015625,-13.5625)
        self.d=3*expand(m,t.tensor(np.fromfile(root/'dose.f32','<f4'),device=m.dev))
        with np.load(root/'coef.npz') as v:
            self.val,self.w=[t.as_tensor(v[k],device=m.dev) for k in ('V','weight')]
    def hidden(self,m,z):
        for label,op in self.plan.items():
            with value(m,op):x=invoke(m,z[0],8)
            yield label+'-2',x
        yield 'pulse-2',next(sweep(m,z,[('signal','standard',self.d)],[8],cap=len(z[0])))[-1]
        yield 'fixed-2',actual(m,z[3],8,3,self.val[None],self.w[None])[0]
    def __call__(self,m,z,r,k):
        if r!=2:return
        assert k==8
        yield 'raw-1',m.exit(z[9])
        for name,value in self.hidden(m,z):yield name,m.exit(value)
def check(m,tx,src):
    h=m.enter(src)[0];base=m.trajectory(src,10)[0]
    for name,p in tx.hidden(m,base):
        assert t.isfinite(p).all()
        if name[:-2] in tx.plan:
            with value(m,tx.plan[name[:-2]]):
                y=m.trajectory(src,8)[0][8]
                assert t.equal(p,y)
        assert t.equal(m.step(h,None,0),base[1])
    seq=src[0].tolist()
    samples=[Entry(i,str(i),0,0,seq[:j],prefix=j-2,chars=2,cut=0) for i,j in enumerate((6,len(seq)))]
    methods,A,S=measure_batch(m,samples,rs=(2,),extra=tx,extrap=False)
    assert 'az-2' in methods and len(methods)==9
    assert np.abs(S[0,:,3]).max()<2.e-5
    print('BC smoke',methods,A.shape,'tokens checked',S.shape[1],flush=True)
@t.inference_mode()
def smoke():
    model=Llama()
    tx=Treatments(model)
    check(model,tx,t.tensor([[33,94,5,721,19500,7,6500,20]]))
def longbank(m,z,tx):
    yield 'raw-10',z[10]
    yield 'raw-9',z[9]
    yield 'raw-8',z[8]
    yield from tx.hidden(m,z)
@t.inference_mode()
def long(m,tx,path,tag,known):
    a,meta=long_examples(m.tok,tag)
    assert digest(a)==known[tag]
    ranges=[4,16,32,64,127,256,512,1024,1536,2047]
    sections=list(zip(ranges,ranges[1:]))+[(4,127),(4,2047),(1024,2047)]
    collect=[];names=None
    for i,row in enumerate(a):
        u=t.tensor(row[None],device=m.dev)
        z=m.trajectory(u[:,:-1],10)[0]
        labels,obs=pack(m,u,z[10],longbank(m,z,tx),4,False)
        if names is None:names=labels
        assert labels==names
        collect.append(obs)
        if i==0 or i%4==3:
            record(path,tag+'-edit',names,np.concatenate(collect,1),sections)
            print('long edits',tag,i+1,flush=True)
    (path/(tag+'-edit.json')).write_text(json.dumps(meta,indent=2))

def worker(out,dev,tag,known):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=Llama(dev);tx=Treatments(m)
    split={'pg':[('lambada',None),('human',None),('mbpp',None)],
           'ru':[('easy',None),('arc',None),('hella',1024)]}
    folder=out/('words' if tag=='pg' else 'choices')
    folder.mkdir(exist_ok=True,parents=True)
    for task,n in split[tag]+[('long',None)]:
        try:
            if task=='long':
                long(m,tx,out,tag,known)
            else:one_task(m,folder,task,n,budget=1536,rs=(2,),extra=tx,extrap=False)
        except Exception as exc:
            traceback.print_exc()
            (out/f'error-bc-{task}-{tag}.txt').write_text(repr(exc))
        gc.collect()
        if 'cuda' in dev:t.cuda.empty_cache()
    print('BC done',tag,flush=True)
