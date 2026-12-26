"""Greedy causal inference for IFM Ouro and a real first-position intervention.

Download and verify the four pinned files with --download. No model code is
downloaded. Reuse an advanced first state with --cache-first for repeated input.
"""
from pathlib import Path
import tempfile,sys,contextlib,argparse,json,time,hashlib,os
import torch as t
from tokenizers import Tokenizer
from ouro_stream import Cached,advance,move,core,sync,direct
from safetensors import safe_open
REV,MODEL,CONFIG,MANIFEST=core.SPECS['ouro'][:4]
FILES={core.SHARD:(MODEL,core.NBYTES,core.SHARD),'config.json':(CONFIG,2037,'config.json'),
       'manifest.json':(MANIFEST,2037,'artifact_manifest.json'),'tokenizer.json':(core.TOKEN_SHA,20636512,'tokenizer/tokenizer.json')}
DEFAULT=Path('cache/bn-assets')
MODES={'full':(4,0),'early':(3,0),'lead':(3,2),'late':(4,2),'one':(3,1)}
def verified(home,download):
    for name in ('manifest.json','config.json','tokenizer.json',core.SHARD):
        dg,sz,remote=FILES[name]
        file=home/name
        if not file.exists():
            if not download:raise FileNotFoundError(f'{file} is missing, pass --download to get the original checkpoint')
            home.mkdir(exist_ok=True,parents=True)
            with tempfile.TemporaryDirectory(dir=home) as p:
                with contextlib.redirect_stdout(sys.stderr):
                    v=core.fetch(core.root('ouro')+remote,Path(p)/name,dg,sz)
                try:os.link(v,file)
                except FileExistsError:pass
                else:continue
        if file.stat().st_size!=sz or core.sha(file)!=dg:
            raise ValueError(f'Size or digest differs from the original {name}, the file was left untouched')
class Rows:
    """Keep the original BF16 file mapped on CPU, promote fetched rows before any arithmetic."""
    def __init__(self,table):self.table=table;self.dtype=t.float32
    def __getitem__(self,ids):return self.table[ids].float()
def load(home,download=False,device='cpu'):
    verified(home,download)
    cfg=json.loads((home/'config.json').read_text())['model']
    assert cfg['model_dim']==1536 and not cfg['qknorm'] and cfg['loop_times']==4
    tokenizer=Tokenizer.from_file(str(home/'tokenizer.json'))
    assert tokenizer.token_to_id('<|endoftext|>')==core.EOS
    with safe_open(str(home/core.SHARD),framework='pt',device='cpu') as src:
        shape=core.shapes(cfg)
        assert set(shape)==set(src.keys())
        def value(name):
            a=src.get_tensor(name)
            if a.dtype!=t.bfloat16 or tuple(a.shape)!=shape[name]:raise ValueError(name)
            if name=='embed.weight' and str(device)=='cpu':return a[:1].float()
            return a.float()
        model=core.Model('ouro',cfg,value,(0,28,4,0))
        move(model,device)
        if str(device)=='cpu':model.embedding=Rows(src.get_tensor('embed.weight'))
    return model,tokenizer

def parse(tok,text,n):
    ids=tok.encode(text,add_special_tokens=False).ids
    if not ids or n<1 or len(ids)+n-1>2048:raise ValueError('Require a prompt and 1 to 2048 positions including generation')
    return ids
def decode(tok,ids):
    return tok.decode(ids,skip_special_tokens=False)

@t.inference_mode()
def generate(m,tok,text,mode='lead',count=1,k=5,precomputed=None):
    if mode not in MODES:raise KeyError(mode)
    if not 1<=k<=50:raise ValueError('Top must be in 1..50')
    ids=parse(tok,text,count)
    v=t.tensor([ids],device=m.dev)
    depth,lead=MODES[mode]
    first=None
    cache_time=0.
    if precomputed is not None and lead:
        key=(id(m),lead,ids[0])
        if key not in precomputed:
            # Cache only the first hidden vector. The input after the first token cannot affect it.
            sync(m);begin=time.perf_counter()
            precomputed[key]=advance(m,v,lead)
            sync(m);cache_time=time.perf_counter()-begin
        first=precomputed[key]
    sync(m);begin=time.perf_counter()
    rt=Cached(m,depth,lead);rt.allocate(1,len(ids)+count-1)
    stream=[];candidates=[]
    for i in range(count):
        h=rt.consume(v,first if not i else None)
        scores=m.logits(h[:,-1]).squeeze(0)
        if not i:
            values,keys=scores.softmax(-1).topk(k)
            candidates=[dict(id=j,p=p,text=decode(tok,[j])) for j,p in zip(keys.tolist(),values.tolist())]
        win=int(scores.argmax())
        stream.append(win)
        if win==core.EOS or win>=tok.get_vocab_size():break
        v=t.tensor([[win]],device=m.dev)
    sync(m);elapsed=time.perf_counter()-begin
    return dict(mode=mode,common=depth,advance=lead,prompt_len=len(ids),first_id=ids[0],
        tokens=stream,continuation=decode(tok,stream),full_text=decode(tok,ids+stream),
        first=candidates,allocated_kv_bytes=rt.kv_bytes,cache_build_seconds=cache_time,elapsed=elapsed)

@t.inference_mode()
def verify(m,tok,text):
    ids=t.tensor([parse(tok,text,1)],device=m.dev)
    if ids.shape[1]<2:raise ValueError('The verification prompt needs at least two tokens')
    rows=[]
    for mode,(d,j) in MODES.items():
        ref=direct(m,ids,d,j)
        truth=m.logits(ref)
        past=advance(m,ids,j) if j else None
        for split in (0,1):
            stream=Cached(m,d,j);stream.allocate(1,ids.shape[1])
            z=stream.consume(ids) if split==0 else t.cat([stream.consume(ids[:,:1],past),stream.consume(ids[:,1:])],dim=1)
            scores=m.logits(z)
            err=float(((scores-truth).norm(dim=-1)/truth.norm(dim=-1)).max())
            changed=int((scores.argmax(-1)!=truth.argmax(-1)).sum())
            if err>=.0003 or changed:raise ArithmeticError((mode,split,err,changed))
            rows.append(dict(mode=mode,split=split,count=ids.numel(),max_relative_error=err,changed=changed))
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,default=DEFAULT)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--mode',choices=list(MODES)+['compare','all'],default='compare')
    parser.add_argument('--text',default='The capital of France is')
    parser.add_argument('--tokens',type=int,default=1)
    parser.add_argument('--top',type=int,default=5)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--cache-first',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    t.set_num_threads(args.threads)
    t.backends.cuda.matmul.allow_tf32=False
    m,tok=load(args.weights,args.download,args.device)
    selected={'compare':['early','lead','full'],'all':list(MODES)}.get(args.mode,[args.mode])
    out=dict(model='IFM/LoopedLM-P1-dense-ouro-336b',revision=REV,prompt=args.text,runs=[])
    if args.verify:out['verification']=verify(m,tok,args.text)
    cache={} if args.cache_first else None
    for mode in selected:
        r=generate(m,tok,args.text,mode,args.tokens,args.top,cache)
        out['runs'].append(r)
        if not args.json:
            print(mode,repr(r['full_text']))
            print('   ',' | '.join(f"{e['text']!r} {100*e['p']:.2f}%" for e in r['first']))
            print('   ',r['allocated_kv_bytes'],'allocated KV bytes',round(r['elapsed'],4),'seconds for this run')
    if not args.json and 'verification' in out:
        print('Checked',sum(r['count'] for r in out['verification']),'positions against direct evaluation')
    if args.json:print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
