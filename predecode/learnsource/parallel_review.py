"""Comparison of four editions, freezing models and validation selections from English CBT."""
from segment_audit import *
from parallel_material import EDITION

def review():
    manifest=json.loads((SEG/'parallel.json').read_text())
    assert manifest['cases_sha']==sha(SEG/'parallel-cases.csv')
    chosen=json.loads((SEG/'references.json').read_text())
    table=[];diff=[]
    for language in EDITION:
        part='parallel-'+language
        meta,packed=loaded(part)
        names=meta['systems'].tolist()
        n=manifest[part]['n']
        groups=meta['topic']
        assert len(groups)==n
        rate=n*T/manifest[part]['measured_bytes']
        ids=[j for j,name in enumerate(names) if single(name)]
        for mode in ('plain','safe'):
            field=packed[mode]
            best=[names[ids[v]] for v in np.argmin(field[:,ids].mean(-1),axis=1)]
            for i,name in enumerate(names):
                losses=field[:,i]
                nll=float(losses.mean())
                row=dict(language=language,mode=mode,target=name,n=n,nll=nll,per_byte=nll*rate,
                    gain_from_raw=float(field[:,names.index('raw')].mean())-nll,
                    maximum=float(packed[mode+'_max'][:,i].max()),
                    **{f'nll_{seed}':float(losses[k].mean()) for k,seed in enumerate(SEEDS)})
                table.append(row)
                if name not in ('full-hybrid','counts-hybrid','post-tiny-hybrid','full-residual-hybrid','counts-residual-hybrid',
                              'full-span','full-substring','tiny-hybrid','local-tiny-post-hybrid',
                              'local-full-post-hybrid','corpus-full-post-hybrid','corpus-full-residual-hybrid'):continue
                references={'best_dev':chosen[mode]['all'],'best_edition':best,'adam_tiny':chosen[mode]['adam_tiny']}
                for ctrl in ('tiny-hybrid','replay-hybrid','full-hybrid','post-full-hybrid','full-span',
                              'full-token','counts-token','counts-residual-dual','full-residual-dual','full-substring',
                              'local-tiny-adam20-hybrid','local-tiny-adam08-hybrid','local-tiny-adam40-hybrid',
                              'local-tiny-post-token','local-tiny-post-hybrid','local-full-post-hybrid',
                              'corpus-full-post-hybrid','local-tiny-residual-dual','corpus-full-residual-dual'):
                    if ctrl!=name:references[ctrl]=[ctrl]*len(SEEDS)
                for label,models in references.items():
                    base=np.stack([field[j,names.index(value)] for j,value in enumerate(models)])
                    improvement=base-losses
                    block_means=np.array([improvement[:,groups==k].mean() for k in np.unique(groups)])
                    out=dict(language=language,mode=mode,target=name,reference=label,models='|'.join(models),n=n,
                             difference=float(improvement.mean()),per_byte=float(improvement.mean()*rate),
                             min_seed=float(improvement.mean(1).min()),max_seed=float(improvement.mean(1).max()),
                             minimum_block=float(block_means.min()),wins=int((block_means>0).sum()))
                    diff.append(out)
                    if label=='best_edition' and name in ('full-hybrid','counts-hybrid','post-tiny-hybrid'):
                        print(language,mode,name,'nll',round(nll,5),'win',round(out['difference'],5),
                              'compared',models,'blocks',out['wins'],flush=True)
    rows(SEG/'parallel-summary.csv',table)
    rows(SEG/'parallel-comparisons.csv',diff)
if __name__=='__main__':review()
