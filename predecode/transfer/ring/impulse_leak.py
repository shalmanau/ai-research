"""Post-hoc direct-signal distributions and off-first activation vs causal leakage."""
from impulse_audit import *
def process():
    panels=[];obs=[]
    for tag in MODELS:
        k=json.loads((ROOT/tag/'711043/choice.json').read_text())['k']
        for split in ('wiki','noise'):
            with np.load(ROOT/tag/f'{split}.npz') as raw:
                h=raw['probes'][:,:k].astype(float)
                names=raw['methods'].tolist()
                y={a:b[:,:,0].astype(float) for a,b in zip(names,raw['scores'])}
            direct=h[:,:,1:,5]
            peak=direct.max((1,2))
            ordinary=y['ordinary'];chosen=y['chosen']
            spill=np.abs(y['other']-ordinary).mean(1)
            first=np.abs(y['first']-chosen).mean(1)
            gain=(ordinary-chosen).mean(1)
            for i in range(len(peak)):
                obs.append(dict(model=tag,split=split,idx=i,peak=peak[i],count=(direct[i]>.01).sum(),spill=spill[i],
                                first_gap=first[i],gain=gain[i]))
            for name,group in [('all',np.ones(len(peak),dtype=bool)),('quiet',peak<=.01),('loud',peak>.01)]:
                if not group.any():continue
                rate=(direct[group]>.01).mean()
                q=dict(model=tag,split=split,group=name,n=int(group.sum()),rate=rate,activity=np.median(direct[group]),
                       peak_median=np.median(peak[group]),spill=spill[group].mean(),first_gap=first[group].mean(),
                       gain=gain[group].mean(),off_gain=(ordinary[group]-y['other'][group]).mean())
                panels.append(q)
                print(tag,split,name,q['n'],'peak median',f"{q['peak_median']:.5g}",'rate',round(rate,5),
                      'mean abs off difference',f"{q['spill']:.5g}",'net',f"{q['off_gain']:.5g}")
    write(panels,ROOT/'leakage.csv');write(obs,ROOT/'leakage-docs.csv')
if __name__=='__main__':process()

