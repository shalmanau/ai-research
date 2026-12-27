"""PathFM S1. Pinned upstream code is external, weights verified before use.

Run with PYTHONPATH=local/pathfm/src:. python -m experiments.paths.probe
"""
import argparse, json, subprocess, time
from pathlib import Path
from unittest.mock import patch

import torch, numpy as np
from experiments.innovation.probe import SOURCES,select,download,CACHE

CODE_REV='8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b'
MODELS={'125m':'18038c93c5188de3323c036c902821102d9e4179',
        '300m':'7a365c501033584acae524dc5fb7331306cf7156'}


def load(size='125m',device='cpu'):
    import pathfm,chronos,transformers
    src=Path(pathfm.__file__).resolve().parents[2]
    rev=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    if rev!=CODE_REV:raise ValueError('check out the pinned upstream code')
    name='pathfm-'+size;md=CACHE/name
    meta={'code':rev,'model':'autogluon/'+name,'revision':MODELS[size],
          'torch':torch.__version__,'chronos':chronos.__version__,
          'transformers':transformers.__version__,'device':device,'numpy':np.__version__}
    for f in ('SHA256SUMS','config.json','model.safetensors'):
        digest=download(f'https://huggingface.co/autogluon/{name}/resolve/{MODELS[size]}/{f}',md/f)
        if f!='SHA256SUMS' and digest+'  '+f not in (md/'SHA256SUMS').read_text():
            raise ValueError(f'wrong digest for {f}')
        meta[f]=digest
    m=pathfm.PathFMPipeline.from_pretrained(str(md),device=device,local_files_only=True,
                     num_samples=32,source_sampling='iid',steps=1,amp=False)
    m.flow.eval()
    return m,meta


@torch.inference_mode()
def draw(model,x,z=None,capture=False):
    """Provide unit-scale Gaussian sources (rows, paths, horizon), or capture iid inputs."""
    import pathfm.sampling as sm
    old=sm.draw_source
    seen=[]
    def inject(batch_size,num_samples,length,*,sampling,device,generator=None,scale=1.):
        if seen:raise ValueError('expected one call, reduce batch')
        if z is None:
            result=old(batch_size,num_samples,length,sampling=sampling,device=device,
                       generator=generator,scale=scale)
        else:
            assert (batch_size,num_samples,length)==tuple(z.shape)
            result=torch.as_tensor(z,device=device,dtype=torch.float32)*scale
        seen.append((result/scale).cpu().numpy())
        return result
    h=32 if z is None else z.shape[-1]
    if z is not None:model.num_samples=z.shape[1]
    a=torch.as_tensor(x[:,None],dtype=torch.float32)
    with patch.object(sm,'draw_source',side_effect=inject):
        out=model.predict_samples(a,prediction_length=h)
    result=torch.stack([p[0] for p in out]).cpu().numpy()
    assert len(seen)==1 and result.shape==seen[0].shape
    if not np.isfinite(result).all():raise ValueError('nonfinite output')
    return (result,seen[0]) if capture else result


def verify(m):
    """Replay the native sampler's source noise and permute rows and draws."""
    m.num_samples=8
    m.set_stream(23)
    x=np.arange(128,dtype='float32')
    x=np.stack([np.sin(x/5),np.cos(x/10)])
    orig,noise=draw(m,x,capture=True)
    again=draw(m,x,noise)
    perm=draw(m,x[::-1].copy(),noise[::-1,::-1].copy())[::-1,::-1]
    alone=draw(m,x[:1].copy(),noise[:1,:1].copy())
    summary={}
    for tag,a,b in [('replay',orig,again),('perm',orig,perm),('alone',orig[:1,:1],alone)]:
        summary[tag]=float(np.max(np.abs(a-b)))
        np.testing.assert_allclose(a,b,atol=2.e-4,rtol=1.e-4)
    return summary


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--dest',type=Path,default=Path('local/s1'))
    a.add_argument('--device',default='cpu')
    a.add_argument('--verify-only',action='store_true')
    args=a.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(411);torch.set_num_threads(1)
    model,metadata=load(device=args.device)
    metadata['validation']=verify(model)
    print(metadata,flush=True)
    (args.dest/'model.json').write_text(json.dumps(metadata,indent=2))
    if args.verify_only:raise SystemExit(0)
    for i,src in enumerate(SOURCES):
        path=args.dest/(src+'.npz')
        if path.exists():continue
        model.set_stream(271+i)
        model.num_samples=128
        data,info=select(src,length=96,horizon=32,cap=8)
        start=time.perf_counter()
        paths=[];sources=[]
        for idx in range(0,len(data['x']),2):
            out,source=draw(model,data['x'][idx:idx+2],capture=True)
            paths.append(out);sources.append(source)
        data.update(paths=np.concatenate(paths),z=np.concatenate(sources))
        info.update(seconds=time.perf_counter()-start,seed=411,stream=271+i,model_seed=model.seed)
        np.savez_compressed(path,**data)
        (args.dest/(src+'.json')).write_text(json.dumps(info,indent=2))
        print(src,info['seconds'],flush=True)
