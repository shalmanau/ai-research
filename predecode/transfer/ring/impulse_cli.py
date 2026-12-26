"""Produce a reversible one-coordinate recipe for a local LoopLM Llama 2x10 checkpoint.

By default this performs eight unedited single-token calls. Neither Q,K nor the
language head are loaded. The file is never written. Functions return a recipe
and apply or undo it on the caller's in-memory state dict.
"""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import json,time,argparse,math
from pathlib import Path
import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F
torch.set_num_threads(1)
PREFIX='model.layers.layers.'

@torch.inference_mode()
def predict(path,seed=711043,*,outward=False,depth=8):
    if depth not in (7,8,9) or (depth!=8 and not outward):
        raise ValueError('The 7- and 9-repeat extensions use the outward rule.')
    with safe_open(str(path),framework='pt',device='cpu') as src:
        embed=src.get_tensor('model.embed_tokens.weight')
        if embed.ndim!=2 or embed.shape[0]<128000 or embed.shape[1]!=1536:
            raise ValueError('Expected Muon Llama 2x10 embedding dimensions.')
        if any('prelude.' in key or 'coda.' in key or key.startswith(PREFIX+'2.') for key in src.keys()):
            raise ValueError('Expected two shared layers without prelude or coda.')
        ids=np.random.default_rng(seed).choice(128000,6,replace=False)
        h=embed[torch.as_tensor(ids)].float()
        blocks=[]
        for j in range(2):
            def tensor(name):
                return src.get_tensor(PREFIX+str(j)+'.'+name+'.weight')
            def layer(name):return tensor(name).float()
            if tensor('mlp.up_proj').dtype!=torch.bfloat16:raise ValueError('BF16 checkpoint required')
            blocks.append((layer('input_layernorm'),layer('self_attn.v_proj'),layer('self_attn.o_proj'),
                           layer('post_attention_layernorm'),layer('mlp.gate_proj'),layer('mlp.up_proj'),
                           layer('mlp.down_proj')))
    samples=[[],[]];velocity=[]
    for step in range(depth):
        start=h
        for j,(pre,Wv,Wo,post,Wg,Wu,Wd) in enumerate(blocks):
            z=F.rms_norm(h,(1536,),pre,1.e-5)
            v=F.linear(z,Wv).reshape(6,3,128).repeat_interleave(4,1).flatten(1)
            h=h+F.linear(v,Wo)
            x=F.rms_norm(h,(1536,),post,1.e-5)
            a=F.silu(F.linear(x,Wg));b=F.linear(x,Wu)
            if step>=3:
                radial=F.linear(F.normalize(h,dim=-1),Wd.T)
                samples[j].append((a,b,x,radial))
            h=h+F.linear(a*b,Wd)
        if step>=3:velocity.append((h-start).norm(dim=-1))
    top=None
    for j,traces in enumerate(samples):
        a,b,x,radial=(torch.stack(seq) for seq in zip(*traces))
        scores=(a*b*radial).mean(1).abs().mean(0)
        row=int(scores.argmax())
        if top is not None and float(scores[row])<=top[0]:continue
        impulse=a[:,:,row,None]*x
        strength=impulse.mean(1).square().mean(0)
        if outward:
            weight=blocks[j][-2][row]
            signs=(impulse*radial[:,:,row,None]).mean((0,1))*weight
            if not (signs>0).any():
                top=(float(scores[row]),j,row,None,None,None)
                continue
            strength=(strength.sqrt()*weight.abs()).masked_fill(signs<=0,-torch.inf)
        col=int(strength.argmax())
        signal=impulse[:,:,col]
        inward=-int(torch.sign((signal*radial[:,:,row]).mean()))
        gain=float(signal.square().mean().sqrt())*float(blocks[j][-1][:,row].norm())
        top=(float(scores[row]),j,row,col,inward,gain)
    _,j,r,c,s,gain=top
    if c is None:
        raise ValueError('Selected row has no outward radial contribution. Leave all weights unchanged.')
    W=blocks[j][-2]
    speed=float(torch.stack(velocity,1).square().mean().sqrt())
    if outward:
        assert s*float(W[r,c])<0
        delta=s*((10-depth)/(depth-4))*speed/max(gain,1.e-20)
    else:
        delta=s*min(.4*speed/max(gain,1.e-20),256*float(W.abs().max()))
    original=float(W[r,c]);replacement=float(torch.tensor(original+delta,dtype=torch.bfloat16))
    return dict(matrix=PREFIX+str(j)+'.mlp.up_proj.weight',row=r,col=c,before=original,after=replacement,
                old_depth=10,new_depth=depth,seed=seed,ids=ids.tolist())

@torch.no_grad()
def apply(state,recipe,undo=False):
    """Update one number in a caller-supplied tensor. Set the loop budget separately."""
    mat=state[recipe['matrix']]
    r,c=recipe['row'],recipe['col']
    source,dest=recipe['before'],recipe['after']
    if undo:source,dest=dest,source
    if mat.shape!=(5376,1536) or mat.dtype!=torch.bfloat16:raise ValueError('Unexpected parameter')
    if float(mat[r,c])!=source:raise ValueError('Source value does not match recipe')
    if float(torch.tensor(dest,dtype=torch.bfloat16))!=dest:raise ValueError('Not exactly representable in BF16')
    mat[r,c]=dest

def check(path,recipe):
    with safe_open(str(path),framework='pt',device='cpu') as src:
        key=recipe['matrix'];old=src.get_tensor(key);state={key:old.clone()}
        apply(state,recipe)
        assert int((state[key]!=old).sum())==int(recipe['after']!=recipe['before'])
        apply(state,recipe,undo=True)
        assert torch.equal(state[key],old)
if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('checkpoint',type=Path)
    args.add_argument('--seed',type=int,default=711043)
    args.add_argument('--outward',action='store_true',help='Use the retrospective outward-contribution rule.')
    args.add_argument('--depth',type=int,choices=(7,8,9),default=8,help='Number of repeats. 7 and 9 require --outward.')
    args.add_argument('--check',action='store_true',help='Test BF16 application and rollback on a private copy')
    cfg=args.parse_args()
    t0=time.perf_counter();recipe=predict(cfg.checkpoint,cfg.seed,outward=cfg.outward,depth=cfg.depth)
    if cfg.outward:recipe['rule']='outward'
    recipe['prediction_seconds']=time.perf_counter()-t0
    if cfg.check:check(cfg.checkpoint,recipe);recipe['rollback_verified']=True
    print(json.dumps(recipe,indent=2))

