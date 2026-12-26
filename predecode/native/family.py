"""Llama3-architecture members of the LoopLM collection. No remote code."""
from llama import *
from basepins import REVISIONS
import gc
for k,(repo,rev,*_) in REVISIONS.items():SOURCES[k]=(repo,rev)
class BaseLoop(Llama):
    def __init__(self,tag,dev='cpu',dtype=t.float32,readout=True,check=True):
        self.tag=tag;self.dev=dev;self.dtype=dtype
        self.tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
        cfg=json.loads(get(tag,'config.json').read_text())
        assert (cfg['hidden_size'],cfg['head_dim'],cfg['num_attention_heads'],cfg['num_key_value_heads'],cfg['rms_norm_eps'])==(1536,128,12,3,1e-5)
        assert not cfg['tie_word_embeddings'] and not cfg['attention_bias'] and not cfg['mlp_bias']
        if tag=='1B-Nonloop':
            self.lead=self.tail=0;self.core=1;self.L=20;self.tied=False
            assert cfg['model_type']=='llama' and cfg['num_hidden_layers']==self.L
        else:
            c=cfg['baseloop']
            assert all(c[x]['type']=='none' for x in ('input_injection','timestep_conditioning','history_injection'))
            assert c['loop_strategy']=='naive_loop'
            self.lead=c['prelude_depth'];self.core=c['shared_depth'];self.L=c['inference_num_loops'];self.tail=c['coda_depth'];self.tied=True
            assert self.core*self.L+self.lead+self.tail==20
        self.cs,self.sn=phases(self.d,cfg['rope_theta'],2048,dev,cfg['rope_scaling'])
        name=REVISIONS[tag][-1]
        f=get(tag,name)
        if check:assert sha(f)==REVISIONS[tag][2]
        from safetensors import safe_open
        with safe_open(f,framework='pt',device='cpu') as fo:
            self.w={k:fo.get_tensor(k).to(device=dev,dtype=t.float32 if 'norm' in k else dtype)
                    for k in fo.keys() if (readout or k!='lm_head.weight')}
        self.E=self.w['model.embed_tokens.weight'];self.head=self.w.get('lm_head.weight')
    def blocks(self,h,phase,start,n):
        for j in range(start,start+n):
            stem='model.'+phase+'.'+('layers.' if self.tied else '')+str(j)+'.'
            y=self.norm(h,stem+'input_layernorm')
            if y.shape[1]==1:
                v=self.linear(y,stem+'self_attn.v_proj')
                p=v.view(*v.shape[:-1],-1,self.d).repeat_interleave(4,-2).flatten(-2)
            else:
                q,k,v=[self.linear(y,stem+'self_attn.'+c+'_proj') for c in 'qkv']
                p=att(q,k,v,self.cs,self.sn,self.d)
            h=h+self.linear(p,stem+'self_attn.o_proj').float()
            y=self.norm(h,stem+'post_attention_layernorm')
            u=F.silu(self.linear(y,stem+'mlp.gate_proj'))*self.linear(y,stem+'mlp.up_proj')
            h=h+self.linear(u,stem+'mlp.down_proj').float()
        return h
    def enter(self,ids):
        x=self.blocks(self.E[ids].float(),'prelude',0,self.lead)
        return x,x
    def step(self,h,anchor,i):
        return self.blocks(h,'layers',0 if self.tied else i,self.core)
    def exit(self,x):
        return self.norm(self.blocks(x,'coda',0,self.tail),'model.norm')
