"""Independent LoopLM family from 'Sparse Layers are Critical to Scaling Looped Language Models'."""
from stories import *
SOURCES['lee']=('ml-ryanlee/ldepth-looped-2x8-1e18-d896','68428af5d4f9011d99d7d38f289d4fc643b56847')
def obtain(tag='lee'):
    print(manifest(tag),flush=True)
    p=get(tag,'model.safetensors')
    if tag=='lee':assert sha(p)=='a7e31984bb9d99a804366996b24db11a29c0656b4c63e295f147ecd2feaa6fa8'
    from safetensors import safe_open
    with safe_open(p,framework='pt',device='cpu') as f:
        print('keys',[(k,f.get_slice(k).get_shape()) for k in f.keys()],flush=True)
if __name__=='__main__':obtain()
class Lee(Stories):
    tag='lee';D=896;d=64;L=8;lead=0;core=2;tail=0;eps=1.e-5
    def __init__(self,dev='cpu',dtype=t.float32,tag='lee'):
        self.tag=tag;self.dev=dev;self.dtype=dtype
        self.tok=Tokenizer.from_file(str(get(tag,'tokenizer.json')))
        cfg=json.loads(get(tag,'config.json').read_text())
        self.core=cfg['num_layers_in_stack'];self.L=cfg['num_stacks']
        self.D=cfg['d_model']
        self.d=self.D//cfg['num_heads']
        assert cfg['model_variant']=='looped' and not cfg['weight_tying']
        self.w=weights(tag,'model.safetensors',dev,dtype)
        self.E=self.w['model.token_embeddings.weight'];self.head=self.w['model.lm_head.weight']
    def norm(self,x,*args):
        return F.rms_norm(x.float(),(self.D,),None,self.eps)
    def enter(self,ids):
        x=self.E[ids].float()
        return x,x
    def step(self,h,anchor,i):
        B,T=h.shape[:2];d=self.d
        for j in range(self.core):
            prefix='model.stack.layers.'+str(j)+'.'
            y=self.norm(h)
            if T==1:
                out=self.linear(y,prefix+'attn.v_proj')
            else:
                q,k,v=[self.linear(y,prefix+'attn.'+c+'_proj').view(B,T,-1,d).transpose(1,2) for c in 'qkv']
                R=self.w[prefix+'attn.rope.rotations'][:T]
                def rot(x):
                    return t.einsum('tdij,bhtdj->bhtdi',R,x.unflatten(-1,(-1,2))).flatten(-2)
                out=F.scaled_dot_product_attention(rot(q),rot(k),v,is_causal=True,scale=1./d).transpose(1,2).reshape(B,T,-1)
            h=h+self.linear(out,prefix+'attn.output_proj').float()
            y=self.norm(h)
            u=F.silu(self.linear(y,prefix+'ffn.w1'))*self.linear(y,prefix+'ffn.w3')
            h=h+self.linear(u,prefix+'ffn.w2').float()
        return h
    def exit(self,x):
        return self.norm(x)
@t.inference_mode()
def pilot_lee(dest='reports/native/ydev-lee',n=256):
    from yfirst import describe,first_ids
    from short import record,ids
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    m=Lee()
    a=ids(m,'validation',1,128)
    z,_=m.trajectory(a)
    for i,x in enumerate(z):
        f=m.unembed(m.exit(x[:,:-1]))
        print(i,round(x[0,0].norm().item(),1),round(x[0,1:].norm(dim=-1).mean().item(),1),
              round(-f.log_softmax(2).gather(2,a[:,1:,None]).mean().item(),4),flush=True)
    record(dest,list(describe(m,dest,np.r_[first_ids(V=50256,n=n),50256])))
