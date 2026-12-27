"""DO. Change four neighbors at fixed shape, same row, no padding, score real questions."""
import json,gzip,sys,time
from pathlib import Path
import numpy as np
from intsafe.answer import choose,source,atom,LETTERS,DIGEST
from intsafe.decoder import sha,session,blank,rt,cpu_meta
from intsafe.decoder_staged import write
def run(dest,lo,hi,base,patch,tokenizer,cfg,arc='AUTO'):
    from tokenizers import Tokenizer
    lo,hi=int(lo),int(hi);dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    files=json.loads(Path('intsafe/decoder_files.json').read_text())['smol']['files']
    for name,p in [('onnx/model_int8.onnx',base),('tokenizer.json',tokenizer),('config.json',cfg)]:
        assert sha(Path(p).read_bytes())==files[name][-1]
    h=sha(Path(patch).read_bytes())
    assert h==json.load(gzip.open('data/dnlocal/dn-smol.json.gz'))['graphs']['local']
    tok=Tokenizer.from_file(tokenizer);cfg=json.loads(Path(cfg).read_text())
    rows=source(tok,1800,None if arc=='AUTO' else arc)[384:]
    letters=[atom(tok,j) for j in LETTERS];tail=atom(tok,'is')
    modes={'base':session(str(base),True,1),'local':session(str(patch),True,1)}
    E=blank(modes['base'],cfg)
    def predict(k,group):
        x=np.asarray([u[1]+[tail] for u in group],dtype='i8')
        b,l=x.shape
        data=dict(input_ids=x,position_ids=np.tile(np.arange(l,dtype='i8'),(b,1)),attention_mask=np.ones_like(x))
        data.update({n:np.repeat(a,b,axis=0) for n,a in E.items()})
        y=modes[k].run(['logits'],data)[0][:,-1].copy()
        assert y.shape==(b,49152) and np.isfinite(y).all()
        return [choose(v,letters) for v in y]
    data=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,threads=1,flags=True,patch=h,
              base=files['onnx/model_int8.onnx'][-1],data=DIGEST,letters=letters,tail=tail,start=lo,stop=hi,runs=[])
    for l in range(lo,hi):
        part=[x for x in rows if len(x[1])==l][:16];assert len(part)==16
        refs=[dict(document=u[0],digest=u[2],gold=u[3],length=l+1,index=i,arms={}) for i,u in enumerate(part)]
        for idx,u in enumerate(part):
            refs[idx]['arms']['serial']=predict('base',[u])[0]
        for flip in (0,1):
            for j in range(2):
                indices=[8*(j^(flip&(t%2)))+t for t in range(8)]
                for k in ('base','local'):
                    pred=predict(k,[part[i] for i in indices])
                    for ix,p in zip(indices,pred):
                        refs[ix]['arms'][k+str(flip)]=dict(p,slot=ix%8,group=j)
        data['runs'].extend(refs)
        print('DO',l,round(time.monotonic()-t0,2),flush=True)
        write(dest,data)
    data['complete']=True;write(dest,data)
if __name__=='__main__':run(*sys.argv[1:])
