"""Differentiate through a greedy-word projection during training, remove it at inference."""
from trie_train import *

RANK=TRIE/'rank'
RANK.mkdir(exist_ok=True)
OBJECTIVES=('forced','free','unforced','forced-fixed','free-fixed','class')
RATES_RANK=(.055,.015,.15)
WEIGHT_MIX=(0.,.25,.5,.75,1.)
SLOPE=(.5,1.,1.5,2.,4.,8.)
SECTIONS=('develop','books','wikipedia','independent')

def training_inputs(records):
    b=array(records)
    gold=[]
    for row in records:
        words=row['lex']['words']
        gold.append(words.index(row['gold']) if row['gold'] in words else -1)
    b['word_label']=t.tensor(gold,dtype=t.long)
    return b

def fit_rank(data,goal,rate,seed):
    tic=time.monotonic()
    head=Weights()
    opt=t.optim.AdamW(head.parameters(),lr=rate,weight_decay=.01)
    order=np.random.default_rng(seed+51677).permutation(1280)
    history=[]
    flat=goal.endswith('-fixed') or goal=='class'
    for j in range(80):
        b=take(data,order[16*j:16*(j+1)])
        q,a=head(b,alpha=.5 if flat else None)
        if goal=='class':
            truth=b['word_label']
            prob=q.gather(1,truth.clamp_min(0)[:,None])[:,0]
            valid=truth>=0
            loss=-(prob.log()*valid).sum()/valid.sum().clamp_min(1)
        else:
            loss=arm_value(b,q,a,goal.split('-')[0]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append([float(loss.detach()),float(grad)])
    record=dict(seed=seed,goal=goal,lr=rate,sha=digest(head),seconds=time.monotonic()-tic,
          order=rowhash(order),parameters=10 if flat else 19,history=history,
          weights={k:v.tolist() for k,v in head.state_dict().items()})
    return head.eval(),record

def train_variants(seed):
    tables=training_inputs(trie_records('training',seed))
    originals=json.loads((TRIE/f'fit-{seed}.json').read_text())
    models={};reports={}
    for goal in OBJECTIVES:
        for index,lr in enumerate(RATES_RANK):
            key=goal+str(index)
            models[key],r=fit_rank(tables,goal,lr,seed)
            if goal in ('forced','free') and not index:
                ref=originals['large-'+goal]
                assert r['sha']==ref['sha'] and r['order']==ref['order'],(goal,r['sha'],ref['sha'])
            reports[key]=r
    write_json(RANK/f'weights-{seed}.json',reports)
    print('fit rank',seed,len(models),'exactly reproduced both old heads',round(sum(v['seconds'] for v in reports.values()),3),flush=True)
    return models

def restore_variants(seed):
    records=json.loads((RANK/f'weights-{seed}.json').read_text())
    out={}
    for key,cfg in records.items():
        head=Weights()
        head.load_state_dict({k:t.tensor(v,dtype=t.double) for k,v in cfg['weights'].items()})
        assert digest(head)==cfg['sha']
        out[key]=head.eval()
    return out

@t.inference_mode()
def configure(tab,head,weight,scale,constant):
    q,a=head(tab,alpha=constant)
    if weight or scale!=1:
        raw=(1.-weight)*q.clamp_min(1.e-300).log()+weight*.25*tab['feature'][:,:,0]
        q=t.softmax((raw*scale).masked_fill(~tab['mask'],-t.inf),1)
    return q,a

def settings(name):
    if name=='anchor':return dict(key='forced0',mode='forced',weight=1.,scale=1.,constant=.5)
    if name=='flat':return dict(key='forced0',mode='free',weight=1.,scale=1.,constant=.5)
    goal=name.split('/')[0]
    mode=name.split('/')[1] if '/' in name else 'free'
    fixed=goal.endswith('-fixed') or goal=='class'
    return dict(key=goal+'0',mode=mode,weight=0.,scale=1.,constant=.5 if fixed else None)

@t.inference_mode()
def eval_setting(tab,models,cfg):
    q,a=configure(tab,models[cfg['key']],cfg['weight'],cfg['scale'],cfg['constant'])
    return arm_value(tab,q,a,cfg['mode'],True)

@t.inference_mode()
def tune_rank(seed,models):
    tab=array(trie_records('develop',seed))
    configs={name:settings(name) for name in (*OBJECTIVES,'anchor','flat','forced/unforced','forced/forced',
                                             'free/unforced','free/forced','unforced/unforced')}
    all_scores=[]
    def rank(cfg):
        out=eval_setting(tab,models,cfg)
        return dict(nll=float(out['nll'].mean()),hit=float(out['hit'].double().mean()))
    for goal in OBJECTIVES:
        grid=[]
        for index,_ in enumerate(RATES_RANK):
            masses=(.2,.5) if goal.endswith('-fixed') or goal=='class' else (None,.2,.5)
            for beta in SLOPE:
                for lam in WEIGHT_MIX:
                    for m in masses:
                        cfg=dict(key=goal+str(index),mode='free',weight=lam,scale=beta,constant=m)
                        value=rank(cfg)
                        grid.append((cfg,value))
                        all_scores.append(dict(goal=goal,**cfg,**value))
        best,_=min(grid,key=lambda item:(-item[1]['hit'],item[1]['nll']))
        configs['tuned-'+goal]=best
    controls=('tuned-free','tuned-unforced','tuned-free-fixed','tuned-class','anchor','flat')
    metrics={name:rank(cfg) for name,cfg in configs.items()}
    chosen=min(controls,key=lambda k:(-metrics[k]['hit'],metrics[k]['nll']))
    detail=dict(configs=configs,control=chosen,metrics=metrics,eligible=list(controls))
    path=RANK/f'selection-{seed}.json'
    if path.exists():assert detail==json.loads(path.read_text())
    write_json(path,detail)
    write_rows(RANK/f'grid-{seed}.csv',all_scores)
    print('validation',seed,chosen,metrics[chosen],'tuned forced',metrics['tuned-forced'],flush=True)
    return detail

def placement(seed,part):
    return trie_records(part,seed)

@t.inference_mode()
def score_seed(seed,part,models):
    selection=json.loads((RANK/f'selection-{seed}.json').read_text())
    records=placement(seed,part)
    present=np.asarray([r['gold'] in r['lex']['words'] for r in records])
    table=array(records)
    labels=sorted(selection['configs'])
    values={name:eval_setting(table,models,selection['configs'][name]) for name in labels}
    labels.append('selected-control')
    values['selected-control']=values[selection['control']]
    result={k:np.stack([values[n][k].numpy() for n in labels]) for k in ('hit','nll','alpha','chosen','bound')}
    if part!='independent':
        with np.load(TRIE/f'{part}-{seed}.npz') as prev:
            for now,old in [('free','large-free'),('forced/forced','large-forced'),
                           ('forced/unforced','large-forced-as-unforced'),('anchor','fixed-forced')]:
                for field in ('hit','nll'):
                    np.testing.assert_allclose(result[field][labels.index(now)],
                        prev[field][prev['models'].tolist().index(old)],rtol=0.,atol=1.e-10)
    path=RANK/f'{part}-{seed}.npz'
    np.savez_compressed(path,models=np.asarray(labels),doc=table['doc'].numpy(),
              topic=table['topic'].numpy(),present=present,**result)
    print('results',seed,part,'sha',sha(path),'peak',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',nargs='+',type=int,default=list(SEEDS))
    args.add_argument('--external',action='store_true')
    ns=args.parse_args()
    for current in ns.seed:
        if not ns.external:
            fitted=train_variants(current)
            tune_rank(current,fitted)
            for part in SECTIONS[:-1]:score_seed(current,part,fitted)
        else:score_seed(current,'independent',restore_variants(current))
