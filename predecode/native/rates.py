"""Resolution of the learned discrete-time integrator for two incompatible loop transformer families."""
from traverse import branch,att,t,F
def addend(m,x,b):
    if m.tag=='llama':return branch(m,x,b)
    if m.tag.startswith('lee'):
        i=b//2;prefix=f'model.stack.layers.{i}.'
        B,T=x.shape[:2];d=m.d
        y=m.norm(x)
        if b%2:
            u=F.silu(m.linear(y,prefix+'ffn.w1'))*m.linear(y,prefix+'ffn.w3')
            return m.linear(u,prefix+'ffn.w2').float()
        if T==1:out=m.linear(y,prefix+'attn.v_proj')
        else:
            q,k,v=[m.linear(y,prefix+'attn.'+c+'_proj').view(B,T,-1,d).transpose(1,2) for c in 'qkv']
            R=m.w[prefix+'attn.rope.rotations'][:T]
            def rot(x):
                return t.einsum('tdij,bhtdj->bhtdi',R,x.unflatten(-1,(-1,2))).flatten(-2)
            out=F.scaled_dot_product_attention(rot(q),rot(k),v,is_causal=True,scale=1./d).transpose(1,2).reshape(B,T,-1)
        return m.linear(out,prefix+'attn.output_proj').float()
    if getattr(m,'tied',False):
        j=b//2
        s=f'model.layers.layers.{j}.'
        if b%2:
            y=m.norm(x,s+'post_attention_layernorm')
            u=F.silu(m.linear(y,s+'mlp.gate_proj'))*m.linear(y,s+'mlp.up_proj')
            return m.linear(u,s+'mlp.down_proj').float()
        y=m.norm(x,s+'input_layernorm')
        q,k,v=[m.linear(y,s+'self_attn.'+c+'_proj') for c in 'qkv']
        return m.linear(att(q,k,v,m.cs,m.sn,m.d),s+'self_attn.o_proj').float()
    raise ValueError(m.tag)
def propagate(m,x,table,role=0,resolution='branch'):
    if role is None:role=0
    assert 0<=role<x.shape[1] and table.shape[1:]==(2*m.core,2)
    sel=(t.arange(x.shape[1],device=x.device)!=role).long()
    factors=table[:,:,sel][...,None]
    for i in range(len(table)):
        if resolution=='turn':
            y=m.step(x,None,i)
            x=x+(y-x)*factors[i,0]
        elif resolution=='layer':
            for j in range(m.core):
                y=x+addend(m,x,2*j)
                y=y+addend(m,y,2*j+1)
                x=x+(y-x)*factors[i,2*j]
        elif resolution=='branch':
            for b in range(table.shape[1]):
                x=x+factors[i,b]*addend(m,x,b)
        else:raise KeyError(resolution)
    return x
