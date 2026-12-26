"""BJ. Matched policies on the same contexts. Store no raw books or hidden states."""
from wordchoice import *
from wordpath import build,trace,encode,groups,Llama,time,sys,Path,Tokenizer,get
import csv,json
DEPTHS=[1,6,7,8,9,10]
@t.inference_mode()
def measure(net,reader,x,prefixes,truth,slice_size=64):
    mask=reader.masks(prefixes,net.dev)
    fixed=dict(zip(DEPTHS,x))
    y=t.as_tensor(truth,dtype=t.long,device=net.dev)
    # A scorer must have no access to the gold token while producing any output.
    labels,a=score(rules(net,fixed,mask),y)
    assert a.shape==(len(labels),len(prefixes),5)
    assert t.isfinite(a).all() and len(set(labels))==len(labels)
    return labels,a.cpu().numpy()
def archive(out,rows,tape,labels):
    scores=np.concatenate(tape,axis=1)
    assert scores.shape==(len(labels),sum(r.length for r in rows),5)
    starts=np.cumsum([0]+[r.length for r in rows[:-1]])
    meta=np.minimum.reduceat(scores[:,:,1],starts,axis=1)
    nll=np.add.reduceat(scores[:,:,0].astype('d'),starts,axis=1)
    payload=dict(index=[r.i for r in rows],group=[r.group for r in rows],overlap=[r.overlap for r in rows],
                  length=[r.length for r in rows],copy=[r.seen for r in rows],upper=[r.starts for r in rows],
                  prefix=[r.n for r in rows],methods=labels,score=scores[:,:,:4],correct=meta,nll=nll)
    # IDs of individual predictions are omitted from the published results.
    with out.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**payload)
    out.with_suffix('.tmp').rename(out)
    print(out.stem,len(rows),'summary',flush=True)
    for k,key in enumerate(labels):
        print('  ',key,round(float(100*meta[k].mean()),3),round(float(nll[k].sum()/scores.shape[1]),4),flush=True)
def crosscheck(z,allrows,methods):
    with np.load('data/nforge/testwords/lambada-0.npz') as data:
        a=data['metrics'][np.argsort(data['index'])]
        modes=list(data['methods'])
    cue=np.array([r.i for r in allrows])
    idx=np.cumsum([0]+[r.length for r in allrows[:-1]])
    hits=np.minimum.reduceat(z[:,:,1],idx,axis=1)
    loss=np.add.reduceat(z[:,:,0].astype('d'),idx,axis=1)
    for here,there in [('full','full'),('raw9','raw-1'),('extrap9','repeat-1'),('raw8','raw-2'),('sum','repeat-2')]:
        k=methods.index(here);j=modes.index(there)
        err=float(abs(loss[k]-a[cue,j,0]).max())
        different=int((hits[k]!=a[cue,j,4]).sum())
        print('nforge',here,len(cue),err,different,flush=True)
        assert err<.01 and different<=1
@t.inference_mode()
def execute(net,name,dest,budget=1408,dev_count=None,maxbatch=None):
    rows=build(net.tok,name,dev_count)
    reader=History(net.tok)
    tape=[];allrows=[]
    begin=time.monotonic()
    for i,b in enumerate(groups(rows,budget)):
        if maxbatch is not None and i>=maxbatch:break
        if dev_count is not None:
            file=Path('cache/wordpath')/f'dev-{dev_count}-{budget}-{i}.npz'
            if not file.exists():break
            with np.load(file) as s:
                assert list(s['index'])==[r.i for r in b] and list(s['depths'])==DEPTHS
                x=t.tensor(s['x'],device=net.dev)
            _,_,past,truth=encode(b)
        else:
            x,past,truth=trace(net,b,DEPTHS)
        outputs=[]
        for j in range(0,len(past),64):
            keys,q=measure(net,reader,x[:,j:j+64],past[j:j+64],truth[j:j+64])
            if not (tape or outputs):names=keys
            assert names==keys;outputs.append(q)
        tape.extend(outputs);allrows.extend(b)
        if i%20==0:print(name,'read',len(allrows),'elapsed',round(time.monotonic()-begin,3),flush=True)
    assert tape
    if dev_count is not None:crosscheck(np.concatenate(tape,1),allrows,names)
    elif maxbatch is None:assert len(rows)==len(allrows)
    archive(Path(dest)/(name+'.npz'),allrows,tape,names)
class Head:
    """Only for re-reading locally cached residuals."""
    def __init__(self):
        from safetensors import safe_open
        self.tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
        self.dev='cpu';self.dtype=t.float32
        with safe_open(get('llama','model.safetensors'),framework='pt',device='cpu') as src:
            self.head=src.get_tensor('lm_head.weight').float()
            self.scale=src.get_tensor('model.norm.weight').float()
    def unembed(self,h):return F.linear(h,self.head)
    def exit(self,h):return F.rms_norm(h,(1536,),self.scale,1.e-5)
def main():
    t.set_num_threads(1)
    p=Path('reports/native/wordpath')
    p.mkdir(parents=True,exist_ok=True)
    count=int(sys.argv[1]) if len(sys.argv)>1 else 256
    execute(Head(),'lambada',p,budget=512,dev_count=count)
if __name__=='__main__':main()
