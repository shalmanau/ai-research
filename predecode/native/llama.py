"""LoopLM-Llama3Arch-2x10-Muon. Two pre-norm blocks shared over ten calls."""
from stories import *
class Llama(Stories):
    tag='llama';D=1536;d=128;L=10;lead=0;core=2;tail=0;eps=1.e-5
    def __init__(self,dev='cpu',dtype=t.float32):
        self.dev=dev;self.dtype=dtype
        self.tok=Tokenizer.from_file(str(get(self.tag,'tokenizer.json')))
        cfg=json.loads(get(self.tag,'config.json').read_text())
        r=cfg['baseloop']
        assert r['input_injection']['type']==r['timestep_conditioning']['type']==r['history_injection']['type']=='none'
        assert r['inference_num_loops']==self.L and r['shared_depth']==2 and r['loop_strategy']=='naive_loop'
        assert cfg['head_dim']==self.d and cfg['hidden_size']==self.D and cfg['rms_norm_eps']==self.eps
        self.w=weights(self.tag,'model.safetensors',dev,dtype)
        self.E=self.w['model.embed_tokens.weight'];self.head=self.w['lm_head.weight']
        self.cs,self.sn=phases(self.d,cfg['rope_theta'],2048,dev,cfg['rope_scaling'])
    def enter(self,ids):
        x=self.E[ids].float()
        return x,x
    def step(self,h,anchor,i):
        for j in range(self.core):
            stem='model.layers.layers.'+str(j)+'.'
            y=self.norm(h,stem+'input_layernorm')
            q,k,v=[self.linear(y,stem+'self_attn.'+c+'_proj') for c in 'qkv']
            h=h+self.linear(att(q,k,v,self.cs,self.sn,self.d),stem+'self_attn.o_proj').float()
            y=self.norm(h,stem+'post_attention_layernorm')
            u=F.silu(self.linear(y,stem+'mlp.gate_proj'))*self.linear(y,stem+'mlp.up_proj')
            h=h+self.linear(u,stem+'mlp.down_proj').float()
        return h
    def exit(self,x):
        return self.norm(x,'model.norm')
