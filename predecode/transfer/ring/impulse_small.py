"""Independent, read-only application of the one-pass formula to four Qwen3-style loop checkpoints."""
from impulse_once import *
from impulse_eval import Full
from impulse_pick import addresses
sys.path.insert(0,str(BASE/'native'))
from smallpins import SMALL_CHECKPOINTS
SMALL=OUT/'small'
class Tiny(Full):
    def __init__(self,src):
        path=BASE/'cache/native/small'/src
        assert src in SMALL_CHECKPOINTS and sha(path)==SMALL_CHECKPOINTS[src]
        self.pin=SMALL_CHECKPOINTS[src]
        allowed=[np._core.multiarray._reconstruct,np.ndarray,np.dtype,np.dtypes.UInt32DType,t.torch_version.TorchVersion]
        with t.serialization.safe_globals(allowed):
            z=t.load(path,map_location='cpu',weights_only=True,mmap=True)
        self.w={k:p.float() for k,p in z['model'].items() if isinstance(p,t.Tensor)}
        self.tag=path.stem
        self.L=16 if '8_to_16' in src else 8
        self.k=self.L*3//4;self.a=self.r=self.L//4
        self.J=4;self.D=256;self.d=32;self.rep=2
        self.eps=1.e-6;self.vmax=16384
        self.E=self.w['embed_tokens.weight'];self.head=self.E
        assert self.E.shape==(self.vmax,self.D)
        if 'lm_head.weight' in self.w:assert t.equal(self.E,self.w['lm_head.weight'])
        self.exit_w=self.w['final_norm.weight']
        def core(pre):
            def get(x):return self.w[pre+x+'.weight']
            return dict(pre=get('input_layernorm'),post=get('post_attention_layernorm'),gate=get('mlp.gate_proj'),
                        up=get('mlp.up_proj').clone(),down=get('mlp.down_proj'),
                        q=get('self_attn.q_proj'),k=get('self_attn.k_proj'),v=get('self_attn.v_proj'),
                        o=get('self_attn.o_proj'),qn=get('self_attn.q_norm'),kn=get('self_attn.k_norm'))
        self.blocks=[core(f'layers.{i}.') for i in range(4)]
        self.far=core('far_block.') if 'far_h0' in src else None
        angle=t.arange(128,dtype=t.float32)[:,None]*(1./(1.e6**(t.arange(0,self.d,2).float()/self.d)))
        self.cs=angle.cos();self.sn=angle.sin();self.muon=True
    def attention(self,h,b):
        x=self.norm(h,b['pre'])
        q,k,v=[F.linear(x,b[key]).unflatten(-1,(-1,self.d)).transpose(1,2) for key in ('q','k','v')]
        q=self.rotate(F.rms_norm(q,(self.d,),b['qn'],self.eps),b)
        k=self.rotate(F.rms_norm(k,(self.d,),b['kn'],self.eps),b)
        k=k.repeat_interleave(2,1);v=v.repeat_interleave(2,1)
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return F.linear(z.transpose(1,2).flatten(-2),b['o'])
    def read(self,z,h0):
        if self.far is not None:
            W=self.w['far_fusion.weight'];b=self.far
            z=F.linear(self.norm(z,self.w['far_terminal_norm.weight']),W[:,:self.D])
            z=z+F.linear(self.norm(h0,self.w['far_h0_norm.weight']),W[:,self.D:])
            z=z+self.attention(z,b)
            x=self.norm(z,b['post'])
            z=z+F.linear(F.silu(F.linear(x,b['gate']))*F.linear(x,b['up']),b['down'])
        return self.norm(z,self.exit_w)

@t.inference_mode()
def freeze():
    rows=[];SMALL.mkdir(parents=True,exist_ok=True)
    for src in SMALL_CHECKPOINTS:
        m=Tiny(src)
        ids=np.random.default_rng(711043).choice(m.vmax,6,replace=False)
        r=autonomous(m,ids[None])[0]
        seq,_,tape=m.single(m.enter(ids),m.k,trace=True)
        choices=addresses(m,seq,tape)
        cell=next(q for q in choices if q['j']==r['j'] and q['row']==r['row'] and q['col']==r['col'])
        rows.append(dict(src=src,pin=m.pin,L=m.L,k=m.k,capture=cell['four_share'],**r))
        print('choice',rows[-1],flush=True)
    dump(rows,SMALL/'choices.json')
    (SMALL/'choices.sha256').write_text(sha(SMALL/'choices.json')+'\n')

@t.inference_mode()
def check():
    assert sha(SMALL/'choices.json')==(SMALL/'choices.sha256').read_text().strip()
    rows=[]
    for row in json.loads((SMALL/'choices.json').read_text()):
        m=Tiny(row['src'])
        assert m.pin==row['pin'] and m.L==row['L'] and m.k==row['k']
        e=edit(row)
        ids=np.random.default_rng(711804).choice(m.vmax,24,replace=False)
        h=m.enter(ids)
        s,v,_=m.single(h,m.L)
        m.apply(e);_,y,_=m.single(h,m.k);m.apply(e,undo=True)
        a,b=score(m,y[None],v)
        ve=(a+b).flatten().numpy()
        u=np.random.default_rng(711143).integers(0,m.vmax,size=(16,48),dtype='int64')
        h=m.enter(u)
        base=m.roll(h,m.L)
        # Compare disjoint single-token paths to the complete causal implementation.
        direct=m.single(h[:,0],m.L)[0]
        together=t.stack([z[:,0] for z in base],1)
        err=float(((direct-together).norm(dim=-1)/together.norm(dim=-1).clamp_min(1.e-9)).max())
        assert err<.005,err
        shift=h.clone();shift[:,0]=direct[:,m.r]
        z={'teacher':base[m.L],'ordinary':base[m.k],'advance':m.roll(shift,m.k)[-1],
           'chosen':m.roll(h,m.k,e)[-1],'first':m.roll(h,m.k,e,'first')[-1],
           'other':m.roll(h,m.k,e,'other')[-1]}
        assert t.equal(z['first'][:,0],z['chosen'][:,0]) and t.equal(z['other'][:,0],z['ordinary'][:,0])
        score_rows=[]
        for name,state in z.items():
            features=m.read(state,h)
            logp=F.linear(features[:,4:-1],m.head).log_softmax(-1)
            if name=='teacher':teacher=logp
            kl=((teacher-logp)*teacher.exp()).sum(-1)
            agree=(teacher.argmax(-1)==logp.argmax(-1)).float()
            score_rows.append(t.stack([kl,agree],-1).numpy())
            del logp
        data=np.stack(score_rows)
        assert np.isfinite(data).all() and (data[0,:,:,0]==0).all()
        np.savez_compressed(SMALL/f'{m.tag}.npz',data=data,methods=list(z),ve=ve)
        w=np.random.default_rng(581299).multinomial(16,np.full(16,1/16),size=20000)/16
        ordinary=data[1,:,:,0].mean(-1,dtype=float)
        for name,obs in zip(z,data):
            kl=obs[:,:,0].mean(-1,dtype=float)
            diff=ordinary-kl
            ratio=(w@diff)/(w@ordinary)
            lo,hi=np.quantile(ratio,[.025,.975])
            rows.append(dict(tag=m.tag,L=m.L,k=m.k,method=name,j=e.j,row=e.row,col=e.col,after=e.after,
                             capture=row['capture'],v_error=ve.mean(),single_rel=err,kl=kl.mean(),
                             agree=100*obs[:,:,1].mean(),gain=diff.mean(),fraction=diff.mean()/ordinary.mean(),
                             lo=lo,hi=hi))
            if name=='chosen':print('held-out',rows[-1],flush=True)
        write(rows,SMALL/'results.csv')
if __name__=='__main__':freeze();check()

