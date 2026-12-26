"""Independent Transformers pass with a temporary physical copy of an edited checkpoint."""
import os
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
from llama_verify import LlamaModel,LlamaConfig,transformers
from knob_model import *
from knob_file import patch
from source import get
from safetensors import safe_open
from tempfile import TemporaryDirectory
import hashlib,shutil

def compare_files(a,b):
    edits=[];start=0
    with a.open('rb') as f,b.open('rb') as g:
        while True:
            x=f.read(2**23);y=g.read(2**23);assert len(x)==len(y)
            if not x:break
            X,Y=[np.frombuffer(u,dtype='<u2') for u in (x,y)]
            edits.extend((start+2*np.where(X!=Y)[0]).tolist());start+=len(x)
    assert len(edits)==1
    return int(edits[0])
def from_disk(m,path,k):
    info=json.loads(get('llama','config.json').read_text())
    kw={key:info[key] for key in ('hidden_size','head_dim','intermediate_size','rms_norm_eps','num_attention_heads',
                           'num_key_value_heads','max_position_embeddings','rope_theta','rope_scaling','attention_bias')}
    cfg=LlamaConfig(**kw,num_hidden_layers=2,pad_token_id=None,vocab_size=16,use_cache=False)
    cfg._attn_implementation='eager'
    lm=LlamaModel(cfg)
    total=0
    with safe_open(path,framework='pt',device='cpu') as src:
        for key in src.keys():total+=math.prod(src.get_slice(key).get_shape())
        assert total==455351808
        lm.norm.load_state_dict({'weight':src.get_tensor('model.norm.weight')})
        for j in (0,1):
            stem=f'model.layers.layers.{j}.'
            lm.layers[j].load_state_dict({key[len(stem):]:src.get_tensor(key) for key in src.keys() if key.startswith(stem)},strict=True)
    lm.layers=t.nn.ModuleList([lm.layers[j%2] for j in range(2*k)])
    lm.config.num_hidden_layers=2*k
    return lm.eval()
@t.inference_mode()
def run(bc=False):
    t.set_num_threads(1)
    source=get('llama','model.safetensors')
    root=Path('reports/native/knob')
    assert shutil.disk_usage('cache').free>source.stat().st_size+300000000
    choice=json.loads((root/'choice.json').read_text())
    plan=[('single',choice['single'],8),('advance',choice['dual']['8'],8),('delay',choice['dual']['12'],12)]
    if bc:
        cases=json.loads(Path('reports/native/edit/frozen.json').read_text())
        plan=[(key,case,8) for key,case in cases.items()]
    m=Llama();v=ids(m,'validation',1,32,offset=52388 if bc else 2300)
    x=m.E[v]
    base=m.trajectory(v,10)[0][-1]
    result=[]
    for key,sel,k in plan:
        with TemporaryDirectory(dir='cache') as tmp:
            out=Path(tmp)/'model.safetensors'
            rec=patch(source,sel,out)
            assert compare_files(source,out)==rec['offset']
            op=as_edit(sel)
            with safe_open(out,framework='pt',device='cpu') as fh:
                assert float(entry(fh.get_tensor(rec['matrix']),op.row,op.col))==op.after
            print('actual file verified',key,rec['edited_sha256'],rec['offset'],flush=True)
            hf=from_disk(m,out,k)
            y=hf(inputs_embeds=x,use_cache=False).last_hidden_state
            del hf
            set_value(m,op)
            trial=m.trajectory(v,k)[0][-1];set_value(m,op,True)
            assert t.equal(m.trajectory(v,10)[0][-1],base)
            p=m.unembed(m.exit(trial));q=m.unembed(y)
            rel=float((q-p).norm()/q.norm())
            top1=int((p.argmax(-1)==q.argmax(-1)).sum())
            assert rel<.0002 and top1==v.numel()
            rec.update(key=key,k=k,rel=rel,top1=top1,total=v.numel(),transformers=transformers.__version__)
            print(key,'relative',rel,top1,v.numel(),flush=True)
            result.append(rec)
        Path('results/bc-disk.json' if bc else 'results/av-disk.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run('bc' in __import__('sys').argv)
