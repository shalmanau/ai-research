"""Positive and negative controls for branching masks, RoPE depth and cache compaction."""
import os,sys,time,gc
os.environ.update(USE_TF='0',USE_FLAX='0',TRANSFORMERS_OFFLINE='1')
from guard.tree_engine import Layout,TreeEngine,t
from guard.certificate import build,spine,paths,verify

def trace(i,layout):
    out=[]
    while i>0:
        out.append(layout.words[i])
        i=layout.parent[i]
    return tuple(reversed(out))

def layout_tests():
    P=((17,6,9,7),(9,18,5,11),(17,6,3),(81,2))
    t0=build(P)
    for n in (1,19):
        layout=Layout(1,t0,16,n)
        nodes=set(paths(t0))
        assert set(trace(i,layout) for i in range(1,layout.n))==nodes
        assert layout.n==len(nodes)+1
        for i in range(layout.n):
            seq=trace(i,layout)
            assert len(seq)==layout.inputs[i,1]
            for j in range(layout.n):
                seq2=trace(j,layout)
                assert bool(layout.inputs[i,j+2])==(seq[:len(seq2)]==seq2)
        for end in nodes|{()}:
            out=[9999]*layout.rows
            k=0
            for w in end:
                out[k]=w;k=layout.lookup[k][w]
            for eos in ((),(6,),(18,),(9999,)):
                for remaining in (1,2,3,len(end)+1):
                    observed,take=layout.finish(out,remaining,eos)
                    assert tuple(observed)==verify(t0,(end+(9999,))[:remaining],eos)
                    assert len(take)==len(observed)
                    assert trace(take[-1],layout)==tuple(observed[:-1])
    print('layout invariants pass',flush=True)

@t.inference_mode()
def validate(root,device='cpu',independent=True):
    st=time.monotonic()
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    engine=TreeEngine(root,cap=64,device=device)
    engine.capture([1,5,15])
    z=[151644,39,1200,155,939,400,641,772,17,7,9,35,980,33,78,2430,31,34,11,151645]
    prompt=z[:11];start=len(prompt)-1
    main=tuple(z[11:15])
    p2=(112,113,114,115)
    p3=main[:2]+(219,220)
    p4=(13,77,34)
    p=[p2,p3,main,p4]
    ax=Layout(prompt[-1],build(p),start,15)
    az=Layout(prompt[-1],build([main,p2,p4,p3]),start,15)
    ax_bad=Layout(prompt[-1],build([(2999,8080,210,60),p3,main,p4]),start,15)
    def get(x):
        engine.prompt(prompt)
        return engine.multi(x.inputs.to(device)).cpu()
    raw=get(ax);changed=get(ax_bad);permuted=get(az)
    q={trace(i,ax):raw[i] for i in range(ax.n)}
    for layout,y in ((az,permuted),(ax_bad,changed)):
        for i in range(layout.n):
            s=trace(i,layout)
            if s in q:
                assert t.equal(q[s].argmax(),y[i].argmax())
                assert (q[s]-y[i]).abs().max().item()<.002
    # Deliberately leak other branches. A genuine negative control must detect this.
    wrong=ax.inputs.clone()
    i=next(i for i in range(ax.n) if trace(i,ax)==main)
    wrong[i,2:2+i+1]=1
    leak=(engine.multi(wrong.to(device))[i].cpu()-q[main]).abs().max().item()
    assert leak>.01
    print('branch permutations and replacements pass, negative control changes logits by',leak,flush=True)
    # Test cache compaction for two deep non-contiguous paths and a neighbouring start.
    maxerr=0.
    for path in (main,p2,p3,p4):
        seq=prompt+list(path)
        exact=engine.forward(t.tensor(seq,device=device),0)
        for j in range(len(path)+1):
            delta=(exact[start+j].cpu()-q[path[:j]]).abs().max().item()
            assert delta<.002
            maxerr=max(maxerr,delta)
        expected=engine.forward(t.tensor([47,16],device=device),len(seq)).cpu()
        for layout in (ax,az):
            get(layout)
            take=[0]
            for w in path:take.append(layout.lookup[take[-1]][w])
            engine.compact(start,take)
            tail=engine.forward(t.tensor([47,16],device=device),len(seq)).cpu()
            err=(expected-tail).abs().max().item()
            assert err<.002 and t.equal(expected.argmax(-1),tail.argmax(-1))
            maxerr=max(maxerr,err)
            actual=engine.step(layout,7)
            guesses=[int(x.argmax().item()) for x in get(layout)]
            assert actual==layout.finish(guesses,7,engine.eos)[0]
    print('branch and compaction max deviation',maxerr,'s',round(time.monotonic()-st,2),flush=True)
    del engine
    gc.collect()
    if independent:
        from transformers import AutoModelForCausalLM
        hf=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,dtype=t.float32,attn_implementation='eager').eval()
        pairs=0;worst=0.
        for path in p:
            x=prompt+list(path)
            ref=hf(t.tensor([x]),use_cache=False).logits[0,start:].cpu()
            pred=t.stack([q[path[:j]] for j in range(len(path)+1)])
            assert t.equal(pred.argmax(-1),ref.argmax(-1))
            worst=max(worst,(ref-pred).abs().max().item());pairs+=len(ref)
        assert worst<.002
        print('independent transformers',len(q),'distinct nodes,',pairs,'comparisons, maximum logit deviation',worst,flush=True)
    print('seconds',round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    layout_tests()
    if len(sys.argv)>1:validate(*sys.argv[1:])
