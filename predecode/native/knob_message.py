"""Score one-parameter candidates by the measured effects on their broadcast V messages."""
from knob_batch import *
from knob_select import winners
def cost(msg,gold,ig):
    raw=gold[...,3:8,:,:].unflatten(-1,(3,128))
    goal=gold[...,5:10,:,:].unflatten(-1,(3,128))
    live=msg[...,3:8,:,:].unflatten(-1,(3,128))
    step=goal-raw
    dist=step.square().sum(-1)
    # Stabilize numerically on axes with tiny full-model changes.
    rel=(live-goal).square().sum(-1)/dist.clamp(min=float(dist.mean())*.0001)
    weights=ig.clamp(min=0)
    weights=weights/weights.sum()
    score=(rel*weights).sum((-1,-2,-3))
    broad=rel.mean((-1,-2,-3))
    first=rel[...,:3,0,1].mean(-1)
    factor=((live-raw)*step).sum(-1)/dist.clamp(min=float(dist.mean())*.0001)
    progress=(factor*weights).sum((-1,-2,-3))
    before=msg[...,:3,:,:];keep=gold[...,:3,:,:]
    early=((before-keep).square().sum(-1)/keep.square().sum(-1).clamp(min=1e-4)).mean((-1,-2))
    act=score+early
    # A separate matched-filter response. Choose unit pressure with small inter-ID variability.
    return dict(ig=score,plain=broad,group=first,pace=progress,prefix=early,balanced=act,
                feedback=(progress-1).square()+early+.05*score)
def pool(root):
    entries=list(select(read_rank(root),nx=2))
    # Do not change any norm for this method. A global scalar affects many head assignments at once.
    settings=[r for r in entries if '_proj' in r['matrix'] and 'mlp' in r['matrix']]
    return list(dict.fromkeys(candidates(settings,[-96,-64,-48,-32,-24,-16,-12,-8,-4,4,8,12,16,24,32,36,40,44,48,56,64,80,96,112,128])))
@t.no_grad()
def scan(root=Path('reports/native/knob'),batch=96):
    t0=time.monotonic();m=First();x=m.enter(source_ids(4))
    z,ref=targets(m,x,10)
    p=np.load('reports/native/switch/noise-8.npz')
    score=t.as_tensor(p['integrated'].sum(-1)[:,:,1],dtype=t.float32)
    assert score.shape==(5,2,3) and np.isfinite(score.numpy()).all()
    choices=pool(root)
    rows=[]
    for i in range(0,len(choices),batch):
        edits=choices[i:i+batch]
        z,y=independent(m,x,edits,8)
        out=cost(y,ref,score)
        for j,op in enumerate(edits):
            row=dict(**op.summary())
            for key,v in out.items():
                assert v.shape==(len(edits),len(x))
                row[key]=float(v[j].mean());row[key+'_std']=float(v[j].std(unbiased=False))
            rows.append(row)
        save_csv(root/'message-scan.csv',rows)
        a=min(rows,key=lambda a:a['balanced'])
        print('count',len(rows),len(choices),'elapsed',round(time.monotonic()-t0,1),as_edit(a),round(a['balanced'],6),
              'progress',round(a['pace'],4),'first',round(a['group'],4),flush=True)
    by={}
    for key in ('balanced','plain','group','feedback'):
        result=min(rows,key=lambda r:r[key])
        by[key]=as_edit(result).summary()
        print(key,by[key],result[key],flush=True)
    (root/'message-choice.json').write_text(json.dumps(by,indent=2)+'\n')
if __name__=='__main__':t.set_num_threads(1);scan()
