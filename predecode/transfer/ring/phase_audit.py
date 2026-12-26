"""Recompute paired effects from held-out windows. No network or original texts needed."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,json,sys,itertools
smoke='--smoke' in sys.argv
paths=[Path(s) for s in sys.argv[1:] if not s.startswith('--')]
SOURCE=paths[0] if paths else (Path('cache/ring/smoke/phase-smoke') if smoke else Path('../data/phase'))
LOOP=paths[1] if len(paths)>1 else Path('../data/loop')
OUT=SOURCE if smoke else Path('results/ring')
OUT.mkdir(exist_ok=True,parents=True)
SEEDS=(173,) if smoke else (173,821,1901)
Q,C,D=(3,4,5) if smoke else (1000,1400,1800)
SPLITS=('pg','wiki')
N=20 if smoke else 320
TRAIN={'old6':'orig','tied4':'r8','tied6':'z33','tied8':'r8deep','late6':'z44','untied4':'r8'}
def rows(file):
    with (SOURCE/file).open() as f:return list(csv.DictReader(f))

def save(rows,file):
    with (OUT/file).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def validate_logic(plans):
    pairs={}
    for name,p in plans.items():
        radius=32 if name=='orig' else 8
        window=2*radius+1
        deps=np.eye(window,dtype=bool)
        for v in p:
            if v<0:
                assert v==-radius
                deps=np.roll(deps,1,axis=0)|np.roll(deps,v,axis=0)
            elif v>0:deps=deps|np.roll(deps,v,axis=0)
        assert np.array_equal(deps,~np.eye(window,dtype=bool))
        if name.startswith('z'):
            assert [v for v in p if v]!=[] and [v for v in p if v]==[1,2,4,-8]
            i=0;slots=[]
            for v in p:
                if v:i+=1
                else:slots.append(i)
            assert name=='z'+''.join(map(str,slots))
            pairs[tuple(slots)]=name
    assert len(plans)==21 and set(pairs)==set(itertools.combinations_with_replacement(range(5),2))

def verify():
    runs=rows('phase_runs.csv');means=rows('phase_means.csv')
    assert len(runs)==164*len(SEEDS) and len(means)==164
    seen={};refs={};params={};max_delta=max_bits=max_acc=max_weight=0.
    meta={}
    for s in SEEDS:
        path=SOURCE/f'phase-s{s}.json'
        desc=json.loads(path.read_text())
        assert bool(desc['smoke'])==smoke and desc['seed']==s and desc['steps']==Q
        assert set(desc['training_sha'])==set(map(str,(Q,C,D)))
        validate_logic(desc['plans'])
        for k in ('dev_sha','dev_targets','evalsha','plans'):
            if k in meta:assert meta[k]==desc[k]
            meta[k]=desc[k]
        labels=set(desc['models'])
        expected={f'{a}-{Q}' for a in TRAIN}|{f'tied4-{C}',f'tied4-{D}'}
        assert labels==expected
        if not smoke:
            priorpath=LOOP/f'loop-tied-s{s}.json'
            prior=json.loads(priorpath.read_text())
            assert prior['targetsha']==desc['training_sha'][str(Q)]
            assert all(prior['eval'][split]['sha']==desc['evalsha'][split] for split in SPLITS)
            with np.load(priorpath.with_suffix('.npz')) as file:prev=dict(file)
            if '--weights' in sys.argv:
                import torch
                torch.set_num_threads(1)
                now=torch.load(path.with_suffix('.pt'),weights_only=True)[f'old6-{Q}']
                old=torch.load(priorpath.with_suffix('.pt'),weights_only=True)
                assert set(now)==set(old)
                max_weight=max(max_weight,max((old[k]-v).abs().max().item() for k,v in now.items()))
        with np.load(path.with_suffix('.npz')) as file:
            assert len(file.files)==166
            for split in SPLITS:
                docs=file[f'{split}_docs']
                if not smoke:assert np.array_equal(prev[f'{split}_docs'],docs)
                if split in refs:assert np.array_equal(refs[split],docs)
                refs[split]=docs
                uniq,cnt=np.unique(docs,return_counts=True)
                assert len(uniq)==(20 if split=='pg' else N) and len(set(cnt))==1 and len(docs)==N
                for label,m in desc['models'].items():
                    assert m['mode'] in TRAIN and m['schedule']==TRAIN[m['mode']]
                    assert m['params']==(99968 if m['mode']=='untied4' else 49856)
                    assert m['depth']==len(desc['plans'][m['schedule']])
                    assert m['step']==int(label.split('-')[1])
                    assert m['direct_delta']<1e-4
                    max_delta=max(max_delta,m['direct_delta'])
                    for name,v in m['eval'][split].items():
                        block=file[f'{label}_{split}_{name}']
                        assert np.isfinite(block).all() and block.shape==(N,2)
                        assert np.allclose(block.mean(0),v,rtol=0,atol=2e-6)
                        assert (block>=0).all() and (block[:,0]<=1).all()
                        assert np.array_equal(np.rint(block[:,0]*256),block[:,0]*256)
                        idx={'orig':'r32','r8':'r8','z33':'r8_d6'}
                        if not smoke and m['mode']=='old6' and name in idx:
                            prev_block=prev[split][:,prior['heads'].index(idx[name]),:2]
                            difference=np.abs(prev_block-block).max(0)
                            max_acc=max(max_acc,difference[0]);max_bits=max(max_bits,difference[1])
                        clustered=np.stack([block[docs==j].astype(float).mean(0) for j in uniq])
                        clustered[:,0]*=100
                        seen[s,label,split,name]=clustered
    assert len(seen)==len(runs)
    assert len({(r['seed'],r['label'],r['split'],r['route']) for r in runs})==len(runs)
    def rowkey(r):return r['label'],r['split'],r['route']
    for r in runs:
        val=seen[(int(r['seed']),)+rowkey(r)].mean(0)
        assert np.allclose(val,[float(r[k]) for k in ('acc','bpb')],rtol=0,atol=8e-6)
    data={}
    for r in means:
        k=rowkey(r)
        assert int(r['seeds'])==len(SEEDS) and k not in data
        val=data[k]=np.stack([seen[(s,)+k] for s in SEEDS])
        assert np.allclose(val.mean((0,1)),[float(r[k]) for k in ('acc','bpb')],rtol=0,atol=8e-6)
    print('verified',len(runs),'rows,',len(data),'means, 21 plans including all 15 placements')
    print('dev targets',meta['dev_targets'],'worst direct window difference',max_delta)
    if not smoke:
        print('prior training SHA, evaluation SHA and clusters match, maximum absolute deviation per window',
              'acc',max_acc,'bpb',max_bits)
        if '--weights' in sys.argv:print('worst absolute deviation from old6 weights',max_weight)
    return data

def estimates(data):
    out=[]
    for split in SPLITS:
        cases=[]
        def sample(tag):
            m,route=tag.split('/')
            label=m if '-' in m else f'{m}-{Q}'
            return data[label,split,route]
        def contrast(name,x,y,u='',v=''):
            delta=sample(x)-sample(y)
            if u:delta-=sample(u)-sample(v)
            cases.append((dict(split=split,effect=name,x=x,y=y,u=u,v=v),delta))
        for suffix in ('','_probe','_affine'):
            a=lambda route:'old6/'+route+suffix
            contrast('extra_steps'+suffix,a('z33'),a('r8'))
            contrast('before_vs_after'+suffix,a('z33'),a('z44'))
            contrast('before_vs_first'+suffix,a('z33'),a('z00'))
            contrast('before_vs_center'+suffix,a('z33'),a('z22'))
            contrast('before_vs_ends'+suffix,a('z33'),a('z04'))
            contrast('extra_context'+suffix,a('orig'),a('z33'))
            if suffix:
                contrast('attenuation'+suffix,'old6/z33','old6/r8',a('z33'),a('r8'))
                for target in ('orig','r8','z33','z44'):
                    contrast('calibration_'+target+suffix,a(target),'old6/'+target)
        for i,j in itertools.combinations_with_replacement(range(5),2):
            contrast(f'placement_z{i}{j}',f'old6/z{i}{j}','old6/r8')
        for mode in ('tied4','tied6','tied8','late6'):
            contrast('extra_steps_'+mode,mode+'/z33',mode+'/r8')
            contrast('before_vs_after_'+mode,mode+'/z33',mode+'/z44')
            contrast('eight_vs_six_'+mode,mode+'/r8deep',mode+'/z33')
        contrast('depth_training_interaction','tied6/z33','tied6/r8','tied4/z33','tied4/r8')
        contrast('depth8_training_interaction','tied8/r8deep','tied8/z33','tied6/r8deep','tied6/z33')
        contrast('placement_training_interaction','tied6/z33','tied6/z44','late6/z33','late6/z44')
        for name,tag,steps in (('six','tied6/z33',C),('late','late6/z44',C),('eight','tied8/r8deep',D)):
            contrast('native_'+name+'_equal_data',tag,'tied4/r8')
            contrast('native_'+name+'_equal_macs',tag,f'tied4-{steps}/r8')
            contrast('native_'+name+'_vs_untied4',tag,'untied4/r8')
        contrast('native_untied4_minus_tied4','untied4/r8','tied4/r8')
        contrast('native_six_pre_minus_post','tied6/z33','late6/z44')
        contrast('context_train_match','tied6/z33','old6/z33')
        contrast('old_native_minus_matched','old6/orig','tied6/z33')
        n=cases[0][1].shape[1]
        rng=np.random.default_rng(81517)
        w=rng.multinomial(n,np.full(n,1/n),size=200 if smoke else 10000)/n
        stacked=np.concatenate([x.mean(0) for row,x in cases],axis=1)
        draws=(w@stacked).reshape(len(w),len(cases),2)
        lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
        for j,(row,x) in enumerate(cases):
            row['groups']=n
            for i,k in enumerate(('acc','bpb')):
                row[k]=x[:,:,i].mean();row[k+'_lo']=lo[j,i];row[k+'_hi']=hi[j,i]
                row[k+'_positive_groups']=int((x[:,:,i].mean(0)>0).sum())
                for seed,v in zip(SEEDS,x[:,:,i].mean(1)):row[f'{k}_{seed}']=v
            out.append(row)
            if row['effect'] in ('extra_steps','extra_steps_probe','extra_steps_affine','before_vs_after',
                                 'native_six_equal_data','native_six_equal_macs','depth_training_interaction',
                                 'native_eight_equal_data','native_eight_equal_macs','placement_training_interaction'):
                print(split,row['effect'],*(round(row[k],3) for k in ('acc','acc_lo','acc_hi')))
    save(out,'phase_effects.csv')

if __name__=='__main__':estimates(verify())
