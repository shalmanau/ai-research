"""Small independent Qwen3-like common-weight core, restricted to first position."""
from smallfiles import fetch
from smallpins import SMALL_CHECKPOINTS
from short import *
def local_tensors(path):
    assert path in SMALL_CHECKPOINTS
    f=fetch(path)
    # Pinned files also contain the training RNG state, a NumPy uint32 vector.
    safe=[np._core.multiarray._reconstruct,np.ndarray,np.dtype,np.dtypes.UInt32DType,t.torch_version.TorchVersion]
    with t.serialization.safe_globals(safe):
        obj=t.load(f,map_location='cpu',weights_only=True,mmap=True)
    return obj
if __name__=='__main__':
    data=local_tensors(next(iter(SMALL_CHECKPOINTS)))
    print('keys',list(data.keys()),flush=True)
    for k in ('config','model_config','cfg'):print(k,str(data.get(k))[:1300])
    for k,v in data['model'].items():
        if 'layers.0.' in k or not k.startswith('layers.'):print(k,list(v.shape))
class Fixed:
    def __init__(self,weights,tag,dev='cpu'):
        self.tag=tag;self.dev=dev
        self.w={k:v.to(dev).float() for k,v in weights.items() if isinstance(v,t.Tensor)}
        self.E=self.w['embed_tokens.weight']
        assert self.E.shape==(16384,256)
        self.D=256;self.eps=1e-6;self.core=4
    def advance(self,h,detail=False):
        updates=[]
        for i in range(4):
            w=lambda k:self.w['layers.'+str(i)+'.'+k+'.weight']
            y=F.rms_norm(h,(256,),w('input_layernorm'),self.eps)
            v=F.linear(y,w('self_attn.v_proj'))
            v=v.view(*v.shape[:-1],4,32).repeat_interleave(2,-2).flatten(-2)
            h=h+F.linear(v,w('self_attn.o_proj'))
            y=F.rms_norm(h,(256,),w('post_attention_layernorm'),self.eps)
            u=F.silu(F.linear(y,w('mlp.gate_proj')))*F.linear(y,w('mlp.up_proj'))
            h=h+F.linear(u,w('mlp.down_proj'))
            if detail:updates.append(h)
        return updates if detail else h
