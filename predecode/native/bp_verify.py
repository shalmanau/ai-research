"""Independent BP disk check, using a fresh temporary copy, then the original reference networks."""
import os,sys,hashlib,json,tempfile,struct,time
from pathlib import Path
import numpy as np
import torch as t
from safetensors import safe_open
import bos_switch as patch
from axis_pilot import load,apply
from axis_prefix import filename
from source import get

def diff(x,y):
    idx=[];n=0
    with x.open('rb') as original,y.open('rb') as edited:
        while True:
            a=original.read(1<<22);b=edited.read(1<<22)
            assert len(a)==len(b)
            if not len(a):break
            if a!=b:
                v=np.frombuffer(a,'u1')!=np.frombuffer(b,'u1')
                idx.extend((np.flatnonzero(v)+n).tolist())
            n+=len(a)
    return n,idx

def check_file(tag,root):
    spec=patch.DEFAULTS[tag]
    source=get('llama','model.safetensors') if tag=='muon' else filename()/spec['file']
    plan=json.loads(Path('reports/native/axis',tag+'-patch.json').read_text())
    with tempfile.TemporaryDirectory(dir=root) as work:
        out=Path(work)/'changed.safetensors'
        q=patch.convert(source,out)
        assert q==plan
        try:patch.convert(source,out)
        except FileExistsError:pass
        else:raise AssertionError('An existing output file could be replaced')
        r=patch.convert(out,reverse=True)
        assert r['input_sha']==q['output_sha'] and r['output_sha']==q['input_sha']
        n,where=diff(source,out)
        assert n==plan['size'] and where==[spec['offset'],spec['offset']+1]
        print('file bytes',tag,n,where,'hash',q['output_sha'],flush=True)
        # Read the new table through the public Safetensors API. The rest of the checkpoint
        # is verified byte for byte and will be opened once after the temporary file closes.
        b=spec['row']
        ids=t.tensor([[b,43,173,552,22,3487,404,1200],
                      [16,179,423,65,1239,476,2711,61],
                      [8609,4203,39,213,b,89,321,4216],
                      [b,b,b,518,1296,1699,100,26]])
        with safe_open(out,framework='pt',device='cpu') as src:
            matrix=src.get_tensor(spec['tensor'])
            assert matrix.dtype==t.bfloat16 and float(matrix[b,spec['column']])==spec['new']
            readback=matrix[ids].float()
            del matrix
    return ids,readback,dict(**q,different_bytes=where,reversible=True,collision_refused=True)
@t.inference_mode()
def run(tag,root):
    start=time.monotonic()
    ids,readback,meta=check_file(tag,root)
    spec=patch.DEFAULTS[tag]
    a=load(tag)
    b,j=spec['row'],spec['column']
    x=a.embed[ids].float()
    manual=x.clone()
    manual[:,:,j][ids==b]=spec['new']
    marks=t.nonzero(readback!=x)
    assert t.equal(manual,readback) and len(marks)==int((ids==b).sum())
    assert t.equal(readback[1],x[1]) and t.equal(readback[2,:4],x[2,:4])
    print('full embeddings identical after independent implementation, changed scalars',len(marks),flush=True)
    # Whole-sequence, two-sided comparison including unseen or late occurrence of the special token.
    feat=apply(t.cat((x,readback)),a.step,a.short)
    native,changed=a.ln(feat).chunk(2)
    assert t.equal(native[1],changed[1]) and t.equal(native[2,:4],changed[2,:4])
    assert not t.equal(native[0,-1],changed[0,-1])
    meta.update(dict(rows=len(ids),time=ids.shape[1],occurrences=len(marks),
        hidden_max_no_bos=float((native[1]-changed[1]).abs().max()),
        hidden_max_before_late_bos=float((native[2,:4]-changed[2,:4]).abs().max())))
    if tag=='ouro':
        # Remap the 32 read-back input rows. The unfused reference touches no hidden history.
        import copy
        source=copy.copy(a.model)
        from ouro_stream import core
        source.embedding=readback.reshape(-1,readback.size(-1))
        oracle=core.literal(source,t.arange(ids.numel()).reshape_as(ids),k=a.short)
    else:
        from single import First
        # Separate single position kernel for a BOS followed by natural or synthetic contents.
        first=First()
        state=apply(readback[:1,0],first.advance,a.short)
        rel=float((state-feat[len(ids):len(ids)+1,0]).norm()/state.norm())
        assert rel<.0005
        meta['isolated_rel']=rel
        from knob_disk_verify import from_disk
        net=from_disk(a.model,get('llama','model.safetensors'),a.short)
        oracle=net(inputs_embeds=readback,use_cache=False).last_hidden_state
    assert oracle.shape==changed.shape
    # Compare all logits in vocabulary blocks to avoid expanding the whole readout tensor at once.
    error=0.;ngood=0
    target=oracle.reshape(-1,oracle.size(-1))
    value=changed.reshape(-1,changed.size(-1))
    for left in range(0,len(value),16):
        h=t.cat((target[left:left+16],value[left:left+16]))
        norms=t.zeros(len(h)//2);ds=t.zeros_like(norms)
        largest=t.full((len(h),),-t.inf);ix=t.zeros_like(largest,dtype=t.long)
        for start_col in range(0,len(a.head),16384):
            z=t.nn.functional.linear(h,a.head[start_col:start_col+16384].float())
            s,r=z.chunk(2)
            norms+=s.square().sum(-1);ds+=(r-s).square().sum(-1)
            big,idx=z.max(-1)
            match=big>largest
            largest[match]=big[match];ix[match]=idx[match]+start_col
        err=float((ds/norms).sqrt().max());error=max(error,err)
        ngood+=int((ix[:len(norms)]==ix[len(norms):]).sum())
    assert error<.0005 and ngood==ids.numel()
    meta.update(dict(max_logit_rel=error,matched=ngood,logits=ngood*len(a.head),
                elapsed=time.monotonic()-start,changed_bos_end_norm=float((native[0,-1]-changed[0,-1]).norm())))
    print('BP disk',json.dumps(meta),flush=True)
    Path('results',f'bp-{tag}-disk.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    t.set_num_threads(1)
    run(sys.argv[1],os.environ.get('BP_TMP','cache'))
