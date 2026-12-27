"""Protocol CO. Reuse the initial prompt, weight digests, tokenizer and public generate API."""
import sys,json,time,platform
from pathlib import Path
from guard import hardware as hw
def trial(tag='s'):
    from importlib.metadata import version
    versions={k:version(k) for k in ('torch','tokenizers','transformers','huggingface_hub','safetensors','kernels','numpy')}
    assert versions['transformers']=='5.27.1'
    print('versions',versions,flush=True)
    root=Path('results')
    out=root/('co-live-'+tag+'.csv')
    meta=dict(versions=versions,model=hw.MODELS[tag],cpu=platform.processor(),threads=1,platform=platform.platform())
    model,tok=hw.load(tag,1,'cpu','float32')
    arms=['base','wide','guard','long','serial']
    z=hw.test(model,tok,6,2,6,'385','shuffle',arms,verbose=False)
    meta['warm']=[(r['arm'],r['calls'],r['same']) for r in z]
    trials=[(10,t) for t in ('shift','shuffle','boundary','clean','replace')]+[(16,'shift')]
    data=[]
    for j,(w,case) in enumerate(trials):
        now=arms[j%5:]+arms[:j%5]
        for r in hw.test(model,tok,w,12,16,'714',case,now,j+1):
            r.update(tag=tag);data.append(r)
        hw.dump(out,data)
        meta.update(n=j+1,done=j+1==len(trials))
        out.with_suffix('.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    print('same',sum(r['same'] for r in data),'of',len(data),'over',sum(r['tokens']>r['limit'] for r in data))
if __name__=='__main__':trial(*sys.argv[1:])
