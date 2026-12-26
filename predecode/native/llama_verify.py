"""Numerical cross-check of the shared Llama core with the official transformers LlamaModel."""
import os
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
from llama import *
import transformers,csv
from transformers import LlamaModel,LlamaConfig
@t.inference_mode()
def verify(T=64):
    m=Llama();cfg=json.loads(get('llama','config.json').read_text())
    kw={k:cfg[k] for k in ('hidden_size','head_dim','intermediate_size','rms_norm_eps','num_attention_heads',
                           'num_key_value_heads','max_position_embeddings','rope_theta','rope_scaling','attention_bias')}
    cfg=LlamaConfig(**kw,num_hidden_layers=2,pad_token_id=None,vocab_size=16,use_cache=False)
    cfg._attn_implementation='eager'
    lm=LlamaModel(cfg)
    lm.norm.load_state_dict({'weight':m.w['model.norm.weight']})
    for j in (0,1):
        p=f'model.layers.layers.{j}.'
        lm.layers[j].load_state_dict({k[len(p):]:v for k,v in m.w.items() if k.startswith(p)},strict=True)
    lm.layers=t.nn.ModuleList([lm.layers[j%2] for j in range(20)])
    lm.config.num_hidden_layers=20
    lm.eval()
    rows=[]
    for text in ['validation','noise']:
        u=t.as_tensor(tokens(m,text,1,T))
        z,_=m.trajectory(u)
        r=lm(inputs_embeds=m.E[u],use_cache=False,output_hidden_states=True)
        assert len(r.hidden_states)==21
        def compare(point,x,y,top=False):
            rel=float((x-y).norm()/y.norm())
            rec=dict(mode=text,point=point,transformers=transformers.__version__,length=T,
                     relative=rel,max_abs=float((x-y).abs().max()),agree=int((x.argmax(-1)==y.argmax(-1)).sum()) if top else None)
            print(rec,flush=True)
            rows.append(rec)
        for i in [1,3,5,7,9]:
            compare('loop-'+str(i),z[i],r.hidden_states[2*i])
        compare('last',m.exit(z[-1]),r.last_hidden_state)
        compare('logits',m.unembed(m.exit(z[-1])),m.unembed(r.last_hidden_state),True)
        with open('results/native_verify.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    assert max(r['relative'] for r in rows)<.001
if __name__=='__main__':t.set_num_threads(1);verify()
