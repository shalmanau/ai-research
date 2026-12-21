"""Shared-layer state interchange in an off-the-shelf ALBERT. No fine-tuning."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import hashlib, time
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
REV='8e2f239c5f8a2c0f253781ca60135db913e5c80c'
FILES={'config.json':'f5b7ef285a15ebbc7043b23284e60ac6f6de8d0a6051e282dfdf81da9351dc03',
       'tokenizer.json':'6e2aa3d5ca4c6841bc36a5028179cb4d63c129931fa18fce38fdb38cec4d2ac3',
       'model.safetensors':'d24c30ec641e40087eed68adf958afe2dab0432790ec3ffa88b31ce773ae33eb'}
def prepare():
    dest=Path(os.environ.get('ALBERT_HOME',Path.home()/'.cache'/'ai-research'/REV)).expanduser()
    dest.mkdir(parents=True,exist_ok=True)
    for name,digest in FILES.items():
        p=dest/name
        if not p.exists():
            import requests
            r=requests.get(f'https://huggingface.co/albert/albert-base-v2/resolve/{REV}/{name}',timeout=120)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest()!=digest:raise ValueError(name)
            p.write_bytes(r.content)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError(name)
    return dest

def pairs(words):
    w=words.split()
    return list(zip(w[::2],w[1::2]))
HEADS=pairs("""dog dogs cat cats child children girl girls boy boys man men woman women teacher teachers
student students king kings queen queens soldier soldiers doctor doctors nurse nurses player players singer singers
worker workers artist artists driver drivers horse horses bird birds writer writers actor actors farmer farmers
lawyer lawyers musician musicians friend friends visitor visitors journalist journalists parent parents guest guests officer officers""")
OBJECTS=pairs('tree trees car cars door doors window windows table tables shop shops building buildings bridge bridges')
assert len(HEADS)==32
def corpus():
    rows=[]
    for case in ('plain','sg','pl'):
        for j,adj in enumerate(('happy','quiet')):
            for i,words in enumerate(HEADS):
                context='' if case=='plain' else ' near the '+OBJECTS[(i+3*j)%8][int(case=='pl')]
                for num,w in enumerate(words):
                    rows.append(dict(case=case,adj=adj,noun=words[0],label=num,
                        text=f'The {w}{context} [MASK] {adj}.'))
    df=pd.DataFrame(rows)
    df['id']=df.index
    df['opposite']=df.id^1
    # Another noun of the same number, with the same intervening phrase.
    df['same']=df.id//64*64+(df.id+16)%64
    return df

def load():
    import torch
    from transformers import AlbertForMaskedLM
    from tokenizers import Tokenizer
    torch.set_num_threads(1)
    dest=prepare()
    tok=Tokenizer.from_file(str(dest/'tokenizer.json'))
    m,info=AlbertForMaskedLM.from_pretrained(dest,local_files_only=True,attn_implementation='eager',output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys']
    assert all('.pooler.' in k for k in info['unexpected_keys'])
    assert (m.config.num_hidden_layers,m.config.num_hidden_groups,m.config.inner_group_num)==(12,1,1)
    return tok,m.eval()

def run():
    import torch
    with torch.inference_mode():
        return _run(torch,*load())

def _run(torch,tok,m):
    t0=time.monotonic()
    df=corpus()
    df.to_csv(ROOT/'sentences.csv',index=False)
    layer=m.albert.encoder.albert_layer_groups[0].albert_layers[0]
    choices=tok.encode('is are',add_special_tokens=False).ids
    assert len(choices)==2
    frames=[]
    for case,p in df.groupby('case',sort=False):
        x=torch.tensor([tok.encode(w).ids for w in p.text])
        opposite=np.arange(len(x))^1
        same=p.same.to_numpy()-p.id.min()
        mask=3 if case=='plain' else 6
        assert (x[:,mask]==tok.token_to_id('[MASK]')).all()
        for other in (opposite,same):
            assert (x[:,2]!=x[other,2]).all() and (x!=x[other]).sum()==len(x)
        states=m.albert(x,output_hidden_states=True).hidden_states
        assert len(states)==13
        def read(h):
            scores=m.predictions(h)[:,choices]
            return (scores[:,1]-scores[:,0]).numpy()
        base=read(states[-1][:,mask])
        # Verify the default forward pass including the official language model head.
        logits=m(x[:8]).logits[:,mask,:][:,choices]
        np.testing.assert_allclose(base[:8],(logits[:,1]-logits[:,0]).numpy(),atol=2e-4)
        for k in range(13):
            h=states[k]
            hm=[mask]
            ht=[2]
            ho=[pos for pos in range(x.shape[1]) if pos not in hm+ht]
            specs=[('mask',hm,opposite),('subject',ht,opposite),('other',ho,opposite),('same_mask',hm,same)]
            batch=[]
            for name,ids,source in specs:
                edited=h.clone()
                edited[:,ids]=h[source][:,ids]
                batch.append(edited)
            # All coordinates swapped or none. Check the identity on real forward passes.
            batch.extend([h[:4],h[opposite[:4]]])
            z=torch.cat(batch)
            for _ in range(k,12):z=layer(z)[0]
            vals=read(z[:,mask])
            expected=np.r_[base[:4],base[opposite[:4]]]
            np.testing.assert_allclose(vals[-8:],expected,atol=2e-4)
            r=pd.DataFrame(dict(id=p.id.values,step=k,clean=base,whole=base[opposite],instant=read(h[:,mask])))
            for (name,_,_),v in zip(specs,vals[:-8].reshape(len(specs),len(h))):
                r[name]=v
                if name!='same_mask':
                    # Complement of a swap is exactly the corresponding reverse-direction swap.
                    r['no_'+name]=v[opposite]
            frames.append(r)
            if k%4==0:print(case,k,round(time.monotonic()-t0,2),'s',flush=True)
    ans=pd.concat(frames,ignore_index=True)
    ans.to_csv(ROOT/'margins.csv',index=False)
    return ans
if __name__=='__main__':run()
