"""Cross-check custom residual blocks against Hugging Face and a separate cached decoder."""
import os
os.environ['USE_TF']='0'
from export import *
import gc,csv
from transformers import AutoModelForCausalLM
@t.inference_mode()
def verify(tag,n=2):
    reader.dtype=t.float32
    m=reader.Decoder(tag,'cpu')
    ids=encoded(m,'valid',n)
    path=Path('cache')/reader.MODELS[tag][0].split('/')[1]
    ref=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=t.float32,attn_implementation='eager').eval()
    u=ref(input_ids=ids,use_cache=False,output_hidden_states=True)
    T=ids.shape[1]
    ix=t.tensor([1,20,20,34,T-1]).expand(n,-1)
    r,_,_=m.step(ids,ix,False)
    x=m.E[ids].float()
    rows=[]
    def check(name,x,y):
        diff=x-y
        top=int((x.argmax(-1)==y.argmax(-1)).sum()) if 'logits' in name else None
        row=dict(model=tag,name=name,n=x.numel()//x.shape[-1],absmax=diff.abs().max().item(),
            norm=(diff.norm()/y.norm()).item(),topagree=top)
        print(row,flush=True)
        assert row['norm']<1e-4
        rows.append(row)
    for i in range(m.L):
        if i in (0,m.L//4,m.L//2,3*m.L//4,m.L-1):check('layer-'+str(i),x,u.hidden_states[i])
        x=block(m,x,i)
    h=m.norm(x,'norm')
    check('norm',h,u.hidden_states[-1])
    y=F.linear(h,m.head)
    check('logits-ref',y,u.logits)
    check('logits-cache',y[:,-1],r)
    return rows
if __name__=='__main__':
    rows=[]
    for tag in (sys.argv[1:] or ['sm','q05']):
        rows.extend(verify(tag));gc.collect()
        with open('results/cortex_verify.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
