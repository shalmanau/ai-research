"""Independent, read-only verification of the outputs of ifm_job.py.
Usage: python verify.py DIRECTORY_CONTAINING_ifm_results [NEW_OUTPUT_DIRECTORY]
Only NumPy and Python standard library. No credentials, models or network.
"""
from pathlib import Path
import csv, json, hashlib, os, sys, math
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
EXPECTED_SCRIPT='53680c76d7aa084d955dc0b00f5366e5957ac04cfe78f6efee87547465a6f526'
CK={
    'middle':('38a1464ce82cbb68e3d088fc2b87e5b2c5427482','5ddec89553a69d883ff305e1af1cbe90caf1fd6c5bc4bd78383fabd1e4a20b49',[8,12,8,8],[32,68,124]),
    'ouro':('e87db19b5e9d5bc188ca2230e0299f260ba579ee','8a91a2536b42f09d369cb087971d7ab141339b1739e6691845adeaa1d99711ab',[0,28,4,0],[32,57,94])}
TOKENS={
    'validation':'8f4c51521faa5f21c7e3ff0045a3b63dbace98b89da0aaad7a30c8369a3ce429',
    'test':'c9556401171d81f6041005c20fb9742e4d077bbb36f60723c3ac312a24b9c556',
    'news':'7473b814b121ea045e7d491892d8f38349d99c12d7f2a076b24f1910157a6ef3'}
NAMES=['agree_full','next_correct','next_nll_nats','kl_full_to_candidate']


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text(encoding='utf-8'))
def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def write(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def close(a,b,tol=1.e-8):np.testing.assert_allclose(a,b,rtol=tol,atol=tol)


def first(root,tag,L):
    n=256;s=L//2;e=2*L;T=e-s
    source=root/tag
    with np.load(source/f'ifm-{tag}.npz',allow_pickle=False) as f:
        X={k:f[k] for k in f}
    assert all(np.isfinite(a).all() for a in X.values())
    assert (int(X['start']),int(X['end']),int(X['L']))==(s,e,L)
    assert X['length'].shape==(T+1,3,n+1) and X['cos'].shape==(T,3,n+1)
    ids=np.random.default_rng(896211).choice(np.arange(2,250000),n,replace=False)
    assert np.array_equal(X['token'],np.r_[ids,0])
    close(X['scale'],[.5,1.,2.])
    length=X['length'].astype('d');cos=X['cos'].astype('d')
    close(length[0],np.array([.5,1.,2.])[:,None]*X['pre'][-1][None,:],1.e-6)
    # Radial increment along the old direction = ||new|| cos(theta) - ||old||.
    lhs=length[1:]*cos-length[:-1]
    den=np.maximum(length[1:],length[:-1])
    radial_error=np.max(np.abs(lhs-X['radius'])/np.maximum(den,1.e-20))
    assert radial_error<1.e-4 and np.max(np.abs(cos))<1.0001
    turns=np.argmin(cos,0)+s+1
    minpos=np.argmin(length,0)+s
    event=np.full((3,n+1),e+1)
    for t in range(e,s-1,-1):
        event[length[t-s]<.08*X['pre'][-1]]=t
    rows=read(source/'first.csv')
    assert len(rows)==3
    report=[]
    for i,rec in enumerate(rows):
        h=turns[i,:n]
        info=dict(alpha=X['scale'][i],start=s,end=e,n=n,median_bend=np.median(h),
                  median_min=np.median(minpos[i,:n]),median_event=np.median(event[i,:n]),
                  median_cos=np.median(np.min(cos[:,i,:n],0)),event_fraction=np.mean(event[i,:n]<=e),
                  length_start=np.median(length[0,i,:n]),length_end=np.median(length[-1,i,:n]),
                  length_min=np.median(length[:,i,:n].min(0)),later=np.mean(h>turns[1,:n]),
                  earlier=np.mean(h<turns[1,:n]),agreement=np.mean(h==np.median(h)),
                  bos_bend=turns[i,n],bos_min=minpos[i,n],bos_event=event[i,n])
        for k,v in info.items():close(v,float(rec[k]),2.e-6)
        report.append(dict(model=tag,**info,radial_error=radial_error,
                           endpoint_bend_fraction=np.mean((h==s+1)|(h==e))))
    print(tag,'first position',[(a['alpha'],a['median_bend'],round(a['median_cos'],6),
          round(a['event_fraction'],4),round(a['endpoint_bend_fraction'],4)) for a in report])
    return rows,report


def panel(root,tag,L,split,tier,n,expected_rows):
    folder=root/tag/split
    checks=load(folder/'checks.json');plan=load(folder/'plan.json')
    assert plan['tier']==tier and plan['scored_tokens']==123 and plan['reads']==expected_rows
    bos=int(split=='validation_bos')
    assert plan['shape']==[n,128+bos] and plan['offset']==4+bos and plan['channels']==NAMES
    expected=load(Path(__file__).with_name('inputs.json'))[split][str(n)]
    for field in ('ids_sha','targets_sha'):
        assert plan[field]==expected[field],(tag,split,n,field)
    if bos:assert plan['first_ids']==[0]*n
    elif n==6:assert plan['ids_sha']==TOKENS[split]
    assert checks['true_better_than_both'] and checks['trajectory_ok']
    assert checks['nll']<min(checks['uniform_nll'],checks['shuffled31_nll'])
    close(checks['uniform_nll'],math.log(250624))
    assert checks['max_ce_error']<1.e-4 and max(checks['pos0_trace_error'])<.005
    if split=='validation':assert checks['unfused_error']<.005
    if tier==2:assert max(checks['outgoing_native_relative_error'],checks['outgoing_KV_relative_error'])<.005
    plan_keys=[('ref','native',L)]+[(op,name,k) for op,name,start,times,args in plan['todo'] for k in times]
    rows=read(folder/'summary.csv');assert len(rows)==len(plan_keys)==expected_rows
    items={};report=[]
    for i,rec in enumerate(rows):
        assert rec['model']=='ifm-'+tag and rec['split']==split and rec['piece']==f'piece-{i:04d}.npz'
        assert (int(rec['sequences']),int(rec['positions']),int(rec['item']))==(n,n*123,0)
        key=(rec['method'],rec['treatment'],int(rec['k']))
        assert key==plan_keys[i] and key not in items
        with np.load(folder/rec['piece'],allow_pickle=False) as f:
            a=f['stats']
        assert a.shape==(1,n,123,4) and np.isfinite(a).all()
        a=a[0].astype('d')
        assert np.isin(a[:,:,:2],[0.,1.]).all() and a[:,:,2].min()>=-1.e-6 and a[:,:,3].min()>-1.e-4
        scores=a.mean((0,1))*[100.,100.,1.,1.]
        close(scores,[float(rec[k]) for k in ('agree','accuracy','nll','kl')])
        close(np.exp(min(scores[2],700)),float(rec['ppl']))
        items[key]=a.mean(1)*[100.,100.,1.,1.]
        rec['piece']=str((folder/rec['piece']).relative_to(root))
    native=lambda k:items[('ref','native',k)]
    close(native(L)[:,0],100.)
    close(native(L)[:,3],0.)
    close(native(L)[:,2].mean(),checks['nll'])
    close(native(L)[:,1].mean(),checks['accuracy'])
    effects=load(folder/'effects.json')
    def pair(method,base,candidate):
        a,b=items[base],items[candidate];k=base[-1]
        delta=a-b
        result=dict(model=tag,split=split,method=method,k=k,n=n,base_nll=a[:,2].mean(),nll=b[:,2].mean(),
                    nll_gain=delta[:,2].mean(),top1_gain_pp=-delta[:,1].mean(),agree_gain_pp=-delta[:,0].mean(),
                    base_kl=a[:,3].mean(),kl=b[:,3].mean(),kl_gain=delta[:,3].mean(),
                    wins=int((delta[:,2]>0).sum()),min_gain=delta[:,2].min(),max_gain=delta[:,2].max())
        report.append(result)
        return result
    for op in ('scale','second'):
        f=pair(op+'-fast',('ref','native',L-1),(op,'0.5',L-1))
        g=pair(op+'-slow',('ref','native',L+1),(op,'2.0',L+1))
        contrast=(items[(op,'2.0',L-1)]-items[(op,'0.5',L-1)]-items[(op,'2.0',L+1)]+items[(op,'0.5',L+1)])[:,2]
        for key,v in [('interaction_advantage',contrast.mean()),('fast_gain',f['nll_gain']),('slow_gain',g['nll_gain']),
                      ('fast_top1_pp',f['top1_gain_pp']),('slow_top1_pp',g['top1_gain_pp'])]:close(v,effects[op][key])
    for r in (2,1):
        k=L-r
        base=('ref','native',k)
        main=pair('H^'+str(r),base,('pre',str(r),k))
        alias=effects['H^'+str(r)]
        for field in ('nll_gain','kl_gain'):close(alias[field],main[field])
        close(alias['top1_pp'],main['top1_gain_pp'])
        close(alias['full_minus_short_nll'],native(L)[:,2].mean()-main['nll'])
        for key in items:
            if key[-1]==k and key[0] in ('last-update','z-LoopCD','h-LoopCD','joint','start','whole-step','restore','pre-channel'):
                pair(key[0]+':'+key[1],base,key)
    print(tag,split,n,'full',np.round(native(L).mean(0),5).tolist(),'H^2, H^1 NLL gain',
          [round(a['nll_gain'],6) for a in report if a['method'].startswith('H^')],
          'Y interaction',round(effects['scale']['interaction_advantage'],5),
          'second',round(effects['second']['interaction_advantage'],5))
    return rows,report,plan


def validate(root,output):
    if not (root/'status.json').is_file():root=root/'ifm_results'
    manifest=load(root/'sha256.json')
    covered=set()
    for path in root.rglob('*'):
        if path.is_file() and path.name!='sha256.json':
            key=path.relative_to(root).as_posix()
            if key not in manifest:
                if path.suffix=='.log':continue
                raise AssertionError('unlisted file '+key)
            assert not path.is_symlink() and digest(path)==manifest[key],key
            covered.add(key)
    assert covered==set(manifest),'missing files'
    status=load(root/'status.json');run=load(root/'run.json')
    assert run['seed']==896211 and run['channels']==NAMES and run['torch_threads']==3
    print('sha256 manifest',digest(root/'sha256.json'),'files',len(covered))
    print('job source reported sha',run['script_sha'])
    if run['script_sha']!=EXPECTED_SCRIPT:print('Source hash differs or unavailable. Check runner wrapper and exact submitted copy.')
    for split,sha in TOKENS.items():assert run['data'][split]['token_sha']==sha
    report=[];allrows=[];allfirst=[];turns=[];bos_pairs=[]
    assert set(status)==set(CK)
    for tag,(revision,weights,shape,reads) in CK.items():
        state=status[tag]
        if not state['ok']:
            print(tag,'failed',state.get('kind','error'));continue
        L=shape[2]
        model=load(root/tag/'model.json')
        assert model['revision']==revision and model['shard_sha']==weights
        assert model['parameters']==1496667648 and model['order']==shape
        assert run['schedule'][tag][0:2]==[revision,weights] and run['schedule'][tag][4:]==shape
        records,info=first(root,tag,L)
        allfirst+=records;turns+=info
        plan=load(root/tag/'budget.json')
        holdout=plan['holdout_n'];assert holdout==state['holdout_n'] and holdout in (0,1,2,3,6)
        assert plan['tier']==state['validation_tier']
        splits=['validation']+(['test','news','validation_bos'] if holdout else [])
        labels={}
        for split in splits:
            tier=plan['tier'] if split=='validation' else 0
            n=6 if split=='validation' else holdout
            rows,data,condition=panel(root,tag,L,split,tier,n,reads[tier])
            labels[split]=condition['targets_sha']
            allrows.extend(rows);report.extend(data)
        if holdout:
            if holdout==6:assert labels['validation']==labels['validation_bos']
            same_targets=load(Path(__file__).with_name('inputs.json'))['validation'][str(holdout)]['targets_sha']
            assert labels['validation_bos']==same_targets
            arr={}
            for split in ('validation','validation_bos'):
                here=root/tag/split
                vals={}
                for row in read(here/'summary.csv'):
                    key=(row['method'],row['treatment'],int(row['k']))
                    with np.load(here/row['piece'],allow_pickle=False) as f:
                        z=f['stats'][0,:holdout].astype('d')
                        vals[key]=z.mean(axis=1)*[100.,100.,1.,1.]
                arr[split]=vals
            for (method,name,k),b in arr['validation_bos'].items():
                u=arr['validation'][method,name,k]
                effect=u-b
                bos_pairs.append(dict(model=tag,n=holdout,method=method,treatment=name,k=k,
                    native_nll=u[:,2].mean(),bos_nll=b[:,2].mean(),bos_nll_gain=effect[:,2].mean(),
                    native_accuracy=u[:,1].mean(),bos_accuracy=b[:,1].mean(),bos_gain_pp=-effect[:,1].mean(),
                    bos_nll_wins=int((effect[:,2]>0).sum()),target_sha=same_targets))
    if all(state['ok'] for state in status.values()):
        assert sorted(allrows,key=lambda r:r['piece'])==sorted(read(root/'summary.csv'),key=lambda r:r['piece'])
        assert allfirst==read(root/'first.csv')
    print('verified score rows',len(allrows),'preplanned and auxiliary contrasts',len(report))
    if output is not None:
        assert output.resolve()!=root.resolve() and root.resolve() not in output.resolve().parents
        output.mkdir(parents=True,exist_ok=True)
        write(output/'ifm-contrasts.csv',report)
        write(output/'ifm-timing.csv',turns)
        write(output/'ifm-bos.csv',bos_pairs)
    return report,turns


if __name__=='__main__':
    if not __debug__:raise SystemExit('Run Python without -O to keep integrity tests enabled')
    if len(sys.argv) not in (2,3):raise SystemExit(__doc__)
    validate(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)==3 else None)
