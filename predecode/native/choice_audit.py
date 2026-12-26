"""CBT table reconstruction with paired document bootstrap and controls for overlapping story fragments."""
from factor_analysis import save,np,Path,sys,json
import hashlib
def measures(score,y,length,after):
    idx=np.arange(len(y))
    losses,cloze,greedy,first,firstok=score.transpose(2,0,1)
    assert np.isin(greedy,[0,1]).all() and np.isin(firstok,[0,1]).all() and np.all(greedy<=firstok)
    assert (cloze+1.e-4>=losses).all() and (losses+1.e-4>=first).all()
    assert np.max(abs(losses[length==1]-first[length==1]),initial=0)<2.e-4
    take=losses[idx,y]
    def correct(x):return (x.argmin(axis=1)==y).astype(float)
    return dict(nll=take,greedy=greedy[idx,y],choice=correct(losses),length_norm=correct(losses/length),
        suffix=correct(cloze),suffix_norm=correct(cloze/(length+after[:,None])),first=firstok[idx,y],choice_first=correct(first),
        mrr=1./(1+(losses<take[:,None]).sum(1)),mass=np.exp(-losses).sum(1))
def interval(rng,metrics,answer_lengths,block):
    a=metrics['az@8'];b=metrics['raw@8']
    unique,ids=np.unique(block,return_inverse=True)
    total=len(unique)
    x=np.column_stack([a['greedy']-b['greedy'],b['nll']-a['nll'],a['choice']-b['choice'],np.ones(len(block)),answer_lengths])
    s=np.zeros((total,x.shape[1]))
    np.add.at(s,ids,x)
    def calc(m):
        return m[...,:3]/m[...,[3,4,3]]
    point=calc(s.sum(0))
    pieces=[]
    for j in range(50):
        count=rng.multinomial(total,np.repeat(1/total,total),500)
        pieces.append(calc(count@s))
    lo,l,h,hi=np.quantile(np.concatenate(pieces,0),[.025/9,.025,.975,1-.025/9],axis=0)
    return [dict(kind=what,groups=total,n=len(block),mean=point[j],low=l[j],high=h[j],lower9=lo[j],upper9=hi[j],
                 threshold=cut,passes=int(lo[j]>=cut)) for j,(what,cut) in enumerate([('greedy',.02),('nll',0.),('choice',.02)])]
def table(part,quick=False):
    base=Path('cache/bl-smoke' if quick else 'data/langpairs/cbt')
    with np.load(base/(part+'.npz')) as file:d={k:v for k,v in file.items()}
    y=d['answer'];n=len(y)
    assert n==(1 if quick else 2500)
    assert (d['idx']==np.arange(n)).all()
    methods=list(d['methods'])
    assert len(set(methods))==12
    if not quick:
        plan=json.loads(Path('reports/native/choice/contract.json').read_text())[part]
        assert d['digest']==plan['digest'] and d['prefix'].sum()==plan['prefix']
        assert len(np.unique(d['group']))==plan['groups']
    loss=d['score'].astype(float);assert loss.shape==(12,n,10,5) and np.isfinite(loss).all()
    length=d['length'];size=length[np.arange(n),y]
    metrics={key:measures(row,y,length,d["trailer"]) for key,row in zip(methods,loss)}
    counts=d['freq'];latest=d['last']
    assert np.all((counts==0)==(latest==-1))
    seen=counts[np.arange(n),y]>0
    exposed=counts.max(1)>0
    heuristic={'nearest':np.argmax(latest,axis=1),'frequency':np.argmax(counts,axis=1),
               'freq-last':np.argmax(counts+np.maximum(0,latest)/(max(1,latest.max())+1),axis=1)}
    res=[];pair=[];tests=[];reasons=[]
    groups=[('all',size>=1),('single',size==1),('multi',size>1),('seen',seen),('unseen',~seen),('same_length',length.min(1)==length.max(1))]
    if part=='NE' and not quick:groups.append(('unambiguous',~np.isin(d['idx'],[1002,1282,1596,2232])))
    if quick:groups=groups[:1]
    if not quick:
        assert int(seen.sum())==plan['answer_seen'] and int((size==1).sum())==plan['single']
    rng=np.random.default_rng(152913)

    for group,mask in groups:
        if not mask.any():continue
        info=dict(group=group,n=mask.sum(),tokens=size[mask].sum())
        if group in ['all','unambiguous'] and not quick:
            sub={k:{v:q[mask] for v,q in row.items()} for k,row in metrics.items()}
            for block in ['group','overlap']:
                for r in interval(rng,sub,size[mask],d[block][mask]):tests.append(dict(subset=group,units=block,**r))
        for key,row in metrics.items():
            cells={k:(v[mask].sum()/info['tokens'] if k=='nll' else v[mask].mean()) for k,v in row.items()}
            res.append(dict(method=key,**info,**cells))
            if key=='az@8':continue
            for metric in ('choice','greedy','suffix','nll','first','length_norm'):
                a,b=[r[metric][mask] for r in (metrics['az@8'],row)]
                p=b-a if metric=='nll' else a-b
                pair.append(dict(**info,reference=key,metric=metric,gain=p.sum()/(info['tokens'] if metric=='nll' else info['n']),
                    improved=(p>0).sum(),damaged=(p<0).sum(),tied=(p==0).sum()))
        reasons.append(dict(**info,**{k:(v[mask]==y[mask]).mean() for k,v in heuristic.items()},
                uniform=.1,always_first=(y[mask]==0).mean(),at_least_one_seen=exposed[mask].mean(),gold_seen=seen[mask].mean()))
    print(part,n,'full scores verified',flush=True)
    if quick:return
    print('CBT',[(r['method'],round(r['greedy'],4),round(r['choice'],4),round(r['nll'],4)) for r in res if r['group']=='all'])
    print('criteria',[(r['kind'],round(r['mean'],5),r['passes']) for r in tests if r['units']=='group' and r['subset']=='all'])
    for k,data in [('scores',res),('paired',pair),('tests',tests),('controls',reasons)]:
        save('bl-'+part+'-'+k,data)
if __name__=='__main__':
    if 'quick' in sys.argv:table('NE',True)
    else:
        for part in ('NE','CN'):table(part)
