"""Small CPU regression for BT's own local trial code. Never executes HF code."""
import os
for name in "MKL_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS".split():
    os.environ[name]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import ast, hashlib, sys, re
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
import torch as t
from thought import trial
from thought.questions import QCodec
from thought.ouro import Store, Weights, Decode
t.set_num_interop_threads(1)
t.set_num_threads(1)
OLD="08c577630c2351ea6a93203ddfdb35be74fcb260f0c647a0532e7b1f4a54c936"
FIXED="d5c88a6f4712cc4d6d6d572fb61f7fb496c3a8ec619e50579329fbc3395d52c3"
OLD_Q="f97961bf075204e5340c9a9bc2531f74f248e558a2a3d70cdac6f169e4b8bbd1"
NEW_Q="e115c12bf9e4229a0946e82da1bb48e56e70937c85c5278c01657688bdf0020b"
def packed(job, expected, parser=False):
    # The locally generated packages are never executed. Read the one reviewed
    # function only, with a digest lock on the entire local trial module.
    tree=ast.parse((ROOT/"runs"/(job+".py")).read_text())
    fname="thought/questions.py" if parser else "thought/trial.py"
    source=next(ast.literal_eval(n.value)[fname] for n in tree.body
                if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="files")
    digest=hashlib.sha256(source.encode()).hexdigest()
    assert digest==expected,(job,digest)
    target='number' if parser else 'diagnosis'
    f=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name==target)
    ns=dict(vars(trial),re=re)
    exec(compile(ast.Module(body=[f],type_ignores=[]),job+"::"+target,"exec"),ns)
    return ns[target]

class FakeCodec:
    # Preserve real token identities for 0-9, }, and the other short IDs.
    # Larger IDs here use a deterministic remapping into the tiny vocabulary.
    digits=[*range(32,42),29]
    suffix=[n%281 for n in [4,198,198,76,4810,277,107]]
    neutral=[n%281 for n in [33359,28,1303,549,20947,260,10115,284,1538,957,3403,2988,30,198]]+suffix
    challenge=[n%281 for n in [33359,28,339,1510,957,2672,10115,436,11798,30,2959,549,29134,260,2988,30,198]]+suffix
    tk=SimpleNamespace(decode=lambda ids,**kw:''.join(str(v-32) if v in range(32,42) else '}' if v==109 else '?' for v in ids))
    number=QCodec.number

def example(seed=90,fuse=False):
    m=Weights(seed=seed,fuse=fuse)
    # Restrict the toy readout to demonstrate the effect on parsed answers.
    ids=[*range(32,42),109]
    tmp=t.zeros_like(m.O)
    tmp[ids]=m.O[ids];tmp[109]*=2.
    m.O=tmp
    return m,FakeCodec(),[[1,52,48,31],[1,30,31,80,54],[1,2,3,121,199,211]]

def check_direct(m,tk,rows,func,arms,verify):
    s=Store(m,len(rows),80)
    pos,_=s.process(rows)
    before=s.kv.clone()
    first,_,logits,*_=func(s,tk,pos,arms,verify,False)
    for i,k in enumerate(pos):
        assert t.equal(before[:,:,:,i,:,:k], s.kv[:,:,:,i,:,:k])
    cache=t.stack([s.kv[:,:,:,i,:,k:k+len(tk.suffix)].clone() for i,k in enumerate(pos)])
    ids=trial.observe(Decode(s),tk,first,pos,'gsm')
    return SimpleNamespace(ids=ids,logits=logits,cache=cache,
                           parsed=[tk.number(x.tolist())[0] for x in ids])

@t.inference_mode()
def main():
    old=packed('btdirect',OLD)
    replay=packed('btreplay',FIXED)
    fixed=packed('btpilot',FIXED)
    old_number=packed('btdirect',OLD_Q,True)
    new_number=packed('btpilot',NEW_Q,True)
    for fuse in [False,True]:
        m,tk,rows=example(fuse=fuse)
        tk.number=old_number.__get__(tk)
        a=check_direct(m,tk,rows,old,[],False)
        b=check_direct(m,tk,rows,old,trial.ARMS,False)
        ident=check_direct(m,tk,rows,old,trial.ARMS,True)
        print(f'fused={fuse} v1 parsed answers plain={a.parsed}, all probes={b.parsed}, with identity={ident.parsed}')
        print(f'v1 first logit tensor identical={t.equal(a.logits,b.logits)}, divergent suffix cache elements={(a.cache!=b.cache).sum().item()}, divergent answer tokens={(a.ids!=b.ids).sum().item()}')
        assert t.equal(a.logits,b.logits) and t.equal(a.ids[:,0],b.ids[:,0])
        assert not t.equal(a.cache,b.cache) and not t.equal(a.ids,b.ids)
        assert t.equal(a.ids,ident.ids) and t.equal(a.cache,ident.cache)
        assert a.parsed!=b.parsed
        for label, fn in [('btreplay',replay),('btpilot',fixed),('current',trial.diagnosis)]:
            parser={'btreplay':old_number,'btpilot':new_number,'current':QCodec.number}[label]
            tk.number=parser.__get__(tk)
            for arms,verify in [(trial.ARMS,False),(trial.ARMS,True),(trial.ARMS[::-1],False),(['shift'],False)]:
                q=check_direct(m,tk,rows,fn,arms,verify)
                assert t.equal(a.cache,q.cache) and t.equal(a.ids,q.ids) and t.equal(a.logits,q.logits)
                if label!='btreplay':assert all(tk.number(row.tolist())[1]==12 for row in q.ids)
            print(label,'all four probe orders/verification cases preserve native cache and answer')
        def run(arms, verify):
            s=Store(m,len(rows),80)
            return trial.runpack(s,Decode(s),tk,rows,['']*len(rows),'gsm',
                                 caps=(3,8,11),arms=arms,verify=verify)[0]
        ref=run([],False)
        for arms,verify in [(trial.ARMS,False),(trial.ARMS,True),(trial.ARMS[::-1],False)]:
            result=run(arms,verify)
            for original,new in zip(ref,result):
                for cap,src in original.items():
                    newrow=new[cap]
                    for k,v in src.items():
                        if k=='branches':
                            for name,branch in v.items():assert branch==newrow[k][name]
                        else:assert v==newrow[k]
        print('current full runpack: all plain predictions and continuations identical across interventions')
if __name__=='__main__':main()
