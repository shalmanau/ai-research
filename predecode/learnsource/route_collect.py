"""Small frozen one-token predictor traces, with next-label and conditioning fields kept separate."""
from segment_model import *

CTX=('entropy','pmax','maxcos','p_history','p_continuation','p_upper')
CACHE_KEYS=('cos','suffix')
ROUTE=HERE/'routing'

@t.inference_mode()
def predictor_arrays(b,chosen):
    """Use only the original static methods selected on validation, never the learned heads."""
    cols=[QUERY.index(k) for k in CTX]
    obs=b['query'][:,:,cols].half().numpy()
    pure=chosen['calibrated']['power']
    chunks=[]
    for i in range(0,len(obs),32):
        row=take(b,slice(i,i+32))
        y=row['temp'][:,:,0]
        warm=row['temp'][:,:,pure]
        values=[y,warm]
        for key in CACHE_KEYS:
            scale=chosen['static'][key]['scale']
            q,_,_=double_policy(policies_fixed(visible_only(row),key,1.,scale))
            valid=(row['width']>0).any(-1)
            pred=t.where(valid,(q*(row['lcp']>0)).sum(-1),warm)
            assert (pred>=0.).all() and (pred<=1.+1.e-10).all()
            values.append(pred)
        chunks.append(t.stack(values,dim=-1).numpy())
    return dict(obs=obs,details=np.concatenate(chunks))

def collect_routes(b,chosen,seed,part):
    trace=predictor_arrays(b,chosen)
    pure=chosen['calibrated']['power']
    out=CACHE/f'route-{part}-{seed}.npz'
    np.savez_compressed(out,**trace)
    ROUTE.mkdir(exist_ok=True)
    write_json(ROUTE/f'input-{part}-{seed}.json',dict(seed=seed,part=part,rows=len(trace["obs"]),
        sha=sha(out),source=sha(CACHE/f'segment-{part}.npz'),keys=list(CTX),power=pure,
        adjustments={k:chosen['static'][k]['scale'] for k in CACHE_KEYS}))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',nargs='+',type=int,default=list(SEEDS))
    parser.add_argument('--part',nargs='+',default=['train','dev'])
    args=parser.parse_args()
    for seed in args.seed:
        c=Core(seed)
        chosen=json.loads((SEG/f'selection-{seed}.json').read_text())
        for part in args.part:
            table,_=material(c,part,extra=[chosen['calibrated']['power']])
            collect_routes(table,chosen,seed,part)
            del table
            gc.collect()
