"""E1 frozen query extraction. See protocol.md. Run from repository root with -m."""
from pathlib import Path
import argparse, json, time
import numpy as np
from experiments.innovation.probe import select, download, SOURCES, CACHE
import torch, chronos, transformers
from chronos import Chronos3Pipeline

MODELS={'synth-mini':'35703147962d70513569703c8a715cade4fc0833',
        'synth-small':'af4bca22dd680c20c9bbdf181292509185115852',
        'synth-base':'4fd8fc67ace6a2c77567042f42dfc9d295c9d23a',
        'mini':'beab35ff4ac40b6a0c1c814cc2911c87af64cc2f',
        'base':'b65dbfd2bd25406babf520e5da5a13a5e94beca2'}
def load_model(variant,device):
    name='chronos-3-'+variant
    rev=MODELS[variant]
    md=CACHE/name
    meta={'model':'amazon/'+name,'revision':rev,'torch':torch.__version__,'chronos':chronos.__version__,
          'transformers':transformers.__version__,'device':device,'numpy':np.__version__}
    if device=='cuda':meta['gpu']=torch.cuda.get_device_name()
    for f in ('config.json','model.safetensors'):
        meta[f]=download(f'https://huggingface.co/amazon/{name}/resolve/{rev}/{f}',md/f)
    m=Chronos3Pipeline.from_pretrained(str(md),device_map=device,dtype=torch.float32,local_files_only=True)
    m.model.eval()
    print('model',meta,flush=True)
    return m,meta

def interval_masks(h,k):
    ranges=np.array([(i,i+w) for w in range(2,k+1) for i in range(h+1-w)],dtype=int)
    cols=np.arange(h)[None,:]
    return ranges, ((cols>=ranges[:,0:1])&(cols<ranges[:,1:2])).astype('float32')

@torch.inference_mode()
def extract(m,x,h,k,batch=12):
    ranges,msk=interval_masks(h,k)
    mask=torch.tensor(msk,device=m.model.device)
    patches=(h+m.model_output_patch_size-1)//m.model_output_patch_size
    levels=[];intervals=[];diffs=[]
    x=torch.as_tensor(x,device=m.model.device,dtype=torch.float32)
    seconds={'level_aggregate':0.,'diff':0.}
    start=time.perf_counter()
    for seq in x.split(batch):
        ids=torch.arange(len(seq),device=seq.device)
        pred=m.model(context=seq,num_output_patches=patches,group_ids=ids,
                     aggregation_mask=mask[None].expand(len(seq),-1,-1))
        levels.append(pred.quantile_preds[:,:,:h].transpose(1,2).cpu().numpy())
        intervals.append(pred.aggregate_preds.cpu().numpy())
    seconds['level_aggregate']=time.perf_counter()-start
    start=time.perf_counter()
    for seq in x.split(96):
        ids=torch.arange(len(seq),device=seq.device)
        pred=m.model(context=torch.diff(seq,dim=-1),num_output_patches=patches,group_ids=ids)
        diffs.append(pred.quantile_preds[:,:,:h].transpose(1,2).cpu().numpy())
    seconds['diff']=time.perf_counter()-start
    data=dict(q=np.concatenate(levels),ag=np.concatenate(intervals),d=np.concatenate(diffs),
              grid=np.array(m.quantiles),ranges=ranges)
    for name in ['q','ag','d']:
        assert np.isfinite(data[name]).all() and (np.diff(data[name],axis=-1)>=0).all(),name
    return data,seconds

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--dest',type=Path,default=Path('local/e1'))
    a.add_argument('--variant',default='synth-mini',choices=MODELS)
    a.add_argument('--cap',type=int,default=96)
    a.add_argument('--length',type=int,default=96)
    a.add_argument('--h',type=int,default=16)
    a.add_argument('--k',type=int,default=16)
    a.add_argument('--sources',nargs='+',default=SOURCES)
    a.add_argument('--batch',type=int,default=12)
    args=a.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(411)
    torch.set_num_threads(1)
    model,metadata=load_model(args.variant,'cuda' if torch.cuda.is_available() else 'cpu')
    (args.dest/'model.json').write_text(json.dumps(metadata,indent=2))
    for src in args.sources:
        outfile=args.dest/(src+'.npz')
        if outfile.exists():continue
        panel,s=select(src,length=args.length,horizon=args.h,cap=args.cap)
        outputs,timing=extract(model,panel['x'],args.h,args.k,batch=args.batch)
        s['seconds']=timing
        print(s,flush=True)
        np.savez_compressed(outfile,**panel,**outputs)
        (args.dest/(src+'.json')).write_text(json.dumps(s,indent=2))
