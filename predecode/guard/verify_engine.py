from guard.engine import Engine,t,Path
import os,gc,time,sys
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0';os.environ['TRANSFORMERS_OFFLINE']='1'
t.set_num_threads(1)
@t.inference_mode()
def run():
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('cache/Qwen2.5-0.5B-Instruct')
    s=time.monotonic()
    vi=Engine(root,cap=97)
    z=[151644,39,1200,155,939,400,641,772,17,7,9,35,980,33,78,2430,31,34,11,151645]
    logits=vi.forward(t.tensor(z),0)
    pred=t.cat([vi.forward(t.tensor(z[j:j+5]),j) for j in range(0,len(z),5)])
    vi.prompt(z[:16]);clean=vi.forward(t.tensor(z[15:]),15)
    print('self', (logits-pred).abs().max().item(),(clean-logits[15:]).abs().max().item(),flush=True)
    for k in range(15,20):
        junk=[800,5000,309,9111,11002]
        vi.forward(t.tensor(junk),k)
        new=vi.forward(t.tensor(z[k:]+junk[:k-15]),k)
        assert t.equal(new[:20-k].argmax(-1),logits[k:].argmax(-1))
    # Same confirmed part, different rejected proposal; compare logits on shared prefix.
    a=vi.forward(t.tensor(z[15:]),15)
    b=vi.forward(t.tensor(z[15:18]+[35172,10053]),15)
    assert t.equal(a[:3],b[:3])
    del vi
    gc.collect()
    print('branches ok',round(time.monotonic()-s,1),flush=True)
    from transformers import AutoModelForCausalLM
    hf=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,dtype=t.float32,attn_implementation='eager').eval()
    y=hf(t.tensor([z]),use_cache=False).logits[0].cpu()
    for x in (logits,pred,clean):
        yy=y[-len(x):]
        print('independent transformers',len(x),(x-yy).abs().max().item(),int((x.argmax(-1)==yy.argmax(-1)).sum()),flush=True)
        assert t.equal(x.argmax(-1),yy.argmax(-1))
        assert (x-yy).abs().max().item()<.002
    print('complete',round(time.monotonic()-s,2))
if __name__=='__main__':run()
