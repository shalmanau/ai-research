"""E2. Alternative repairs and adversarial measurement error, conditional on moments."""
import time,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .runs import repair,flows,event_curves
from .bounds import sharp_full
from .robust import RunPolytope
from .evaluate import SOURCES,prep

def case(poly,raw,coherent,truth):
    projected=poly.project(raw)
    slack=poly.minimum_slack(raw)
    free_slack=poly.minimum_slack(raw,move_singletons=True)
    stats=dict(slack=slack,free_slack=free_slack,actual=int(truth[0,3]))
    for tag,q in [('local',coherent),('global',projected)]:
        lo,hi=sharp_full(q[None],poly.k)[0]
        stats[tag+'_lo']=lo
        stats[tag+'_hi']=hi
        mass=flows(q[None])[0][poly.keys]
        change=np.abs(q-raw)[poly.keys]
        stats[tag+'_zeros']=(mass<1e-8).mean()
        stats[tag+'_maxchange']=change.max()
        stats[tag+'_rmschange']=np.mean(change**2)**.5
        pred=event_curves(q[None])[0,0]
        stats[tag+'_rps']=np.mean((pred-truth[0])**2)
        stats[tag+'_decision']=pred[3]>=.2
        stats[tag+'_loss']=1-int(truth[0,3]) if pred[3]>=.2 else 4*int(truth[0,3])
    for key,ref,rad,free in [('noisy',raw,slack+.02,False),('band',coherent,.02,False),
                             ('free',raw,free_slack+.02,True)]:
        for suff,lim in [('',None),('2',2)]:
            lo,hi=poly.identified(ref,rad,max_len=lim,move_singletons=free)
            stats[key+suff+'_lo']=lo;stats[key+suff+'_hi']=hi
        assert stats[key+'_lo']>=stats[key+'2_lo']-1.e-7
        assert stats[key+'_hi']<=stats[key+'2_hi']+1.e-7
    return stats

def report(table):
    measures=[]
    for col in table:
        if col.endswith('_lo'):
            name=col[:-3]
            lo,hi=table[col],table[name+'_hi']
            table[name+'_width']=hi-lo
            table[name+'_fixed']=(hi<.2)|(lo>=.2)
            measures.extend([name+'_width',name+'_fixed'])
    for c in ('slack','free_slack','actual','local_zeros','global_zeros','local_maxchange','global_maxchange',
              'local_rmschange','global_rmschange','local_rps','global_rps','local_loss','global_loss'):
        measures.append(c)
    return table.groupby('source')[measures].mean()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--start',type=int,default=0)
    a.add_argument('--stop',type=int,default=12)
    a.add_argument('--dest',type=Path,default=Path('local/e2'))
    args=a.parse_args();args.dest.mkdir(exist_ok=True,parents=True)
    poly=RunPolytope(16,4)
    output=[]
    for source in SOURCES:
        with np.load(Path('local/e1')/(source+'.npz')) as file:raw,truth,u=prep(dict(file))
        t=time.perf_counter()
        q=repair(raw)
        for i in range(args.start*3,args.stop*3):
            dst=args.dest/(source+'_'+str(i)+'.csv')
            if dst.exists():
                output.append(pd.read_csv(dst))
                continue
            row=case(poly,raw[i],q[i],truth[i]);row['source']=source;row['case']=i
            df=pd.DataFrame([row]);df.to_csv(dst,index=False)
            output.append(df)
        print(source,len(output),round(time.perf_counter()-t,2),'s',flush=True)
    result=report(pd.concat(output,ignore_index=True))
    result.to_csv(Path(__file__).parent/'results'/f'robust_{args.start}_{args.stop}.csv')
    print(result.mean().round(6).to_string())
