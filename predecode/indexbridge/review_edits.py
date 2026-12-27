"""Reaudit CQ/CR using public benchmark data. Code strings treated only as text."""
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
import hashlib, json, struct, csv, gzip, math, random, os
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from tokenizers import Tokenizer

CACHE=Path('../cache/cq')
RESULT=Path('../results')
SOURCE={
    'cie': ('canitedit.jsonl','c8aca24b90b478af3c7137ad42229061d75b4a0acf9ec22b1d454a4959c73609',21,105),
    'hef': ('human_eval_fix.jsonl','d7362d8c004ed1fc46ebcd18393018b166d2333045d302cf40ccb4272a63ac27',32,164)}
W=(8,16,32)

def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else path.open()) as f:
        yield from csv.DictReader(f)


def distance(x,y):
    # Myers bit-vector DP, full target as pattern, track best cost against source prefixes.
    if not y:
        return 0
    mask=defaultdict(int)
    for i,token in enumerate(y):
        mask[token]|=1<<i
    D=ans=len(y)
    top=1<<(D-1)
    vp,vn=-1,0
    for ch in x:
        x0=mask[ch]|vn
        d0=(((vp+(x0&vp))^vp)|x0)
        hp=vn|~(d0|vp)
        hn=d0&vp
        D += int(bool(hp&top))-int(bool(hn&top))
        ans=min(ans,D)
        hp=1|(hp<<1)
        vp=(hn<<1)|~(d0|hp)
        vn=hp&d0
    return ans


def basic_dp(x,y):
    D=list(range(len(y)+1))
    ans=D[-1]
    for ch in x:
        E=[D[0]+1]
        for j,t in enumerate(y):
            E.append(min(D[j]+(ch!=t),D[j+1]+1,E[-1]+1))
        ans=min(ans,E[-1])
        D=E
    return ans


def confirm_dp():
    rng=random.Random(2741)
    for _ in range(500):
        x=rng.choices(range(7),k=rng.randrange(80))
        y=rng.choices(range(7),k=rng.randrange(80))
        assert distance(x,y)==basic_dp(x,y)


def clean(name,T):
    source,sha,ntrain,ngroups=SOURCE[name]
    raw=CACHE/source
    assert digest(raw.read_bytes())==sha
    meta={int(r['id']):r for r in read(CACHE/(name+'-rows.csv'))}
    groups=set(int(r['group']) for r in meta.values())
    assert len(groups)==ngroups
    train=set(sorted(groups,key=lambda g:digest(str(g).encode()))[:ntrain])
    files={p:(CACHE/(name+'-'+p+'.bin')).open('rb') for p in ('dev','held')}
    keys=defaultdict(set)
    collisions=defaultdict(set)
    seen=set()
    out={}
    stats=Counter()
    checks=0
    @lru_cache(maxsize=256)
    def encode(s):
        return tuple(T.encode(s,add_special_tokens=False).ids)
    with raw.open() as f:
        for i,line in enumerate(f):
            v=json.loads(line)
            g=int(v['metadata']['dataset_sample'].split('/')[-1]); lang=v['metadata']['language']
            xstr,ystr=v['source'],v['prediction'] or ''
            hs,ht=digest(xstr.encode()),digest(ystr.encode())
            split='dev' if g in train else 'held'
            keys[split+'_x'].add(hs)
            keys[split+'_group'].add(g)
            collisions[hs].add(g)
            if ystr:
                keys[split+'_y'].add(ht)
                keys[split+'_xy'].add((hs,ht))
            if i not in meta:
                stats['excluded']+=1
                continue
            row=meta[i];checks+=1
            assert split==row['split'] and g==int(row['group']) and row['language']==lang
            assert row['model']==v['metadata']['preds_path'].split('/')[-1].split('.run_')[0]
            key=(g,lang,hs,ht)
            assert int(row['dup'])==int(key in seen);seen.add(key)
            x,y=encode(xstr),encode(ystr)
            assert (len(x),len(y))==(int(row['p']),int(row['n']))
            stats[split]+=1
            if not len(y):
                stats['empty_'+split]+=1
                continue
            file=files[split]
            header=struct.unpack('<IIIQ',file.read(20))
            size=len(x)+len(y)
            assert header==(int(name=='hef'),len(x),len(y),i)
            assert struct.unpack('<%dI'%size,file.read(size*4))==x+y
            stats['tokens_'+split]+=len(y)
            d=distance(x,y)
            out[i]=dict(group=g,lang=lang,split=split,n=len(y),dup=bool(int(row['dup'])),
                        d=d,hs=hs,ht=ht,model=row['model'])
    assert len(meta)==checks
    for f in files.values():
        assert not f.read(1); f.close()
    assert not (keys['dev_x']&keys['held_x'])
    assert not (keys['dev_group']&keys['held_group'])
    components={g:frozenset((g,)) for g in groups}
    for G in collisions.values():
        block=frozenset().union(*(components[g] for g in G))
        for g in block:
            components[g]=block
    assert not {components[g] for g in train}&{components[g] for g in groups-train}
    for v in out.values():
        v['component']=min(components[v['group']])
    stats.update(dict(groups=ngroups,groups_dev=ntrain,groups_held=ngroups-ntrain,
                 components_held=len({components[g] for g in groups-train}),
                 shared_targets=len(keys['dev_y']&keys['held_y']),
                 distinct_sources_held=len(keys['held_x']),distinct_targets_held=len(keys['held_y'])))
    print(name, dict(stats),flush=True)
    return out,keys,dict(stats)


def collect(name,part,rows):
    ids=set(i for i,v in rows.items() if v['split']==part)
    table=defaultdict(dict)
    nongreedy=Counter()
    tag=name+'-'+part
    for r in read(RESULT/('cq-'+tag+'.csv.gz')):
        i=int(r['id']);v=rows[i];d,n=v['d'],v['n']
        assert i in ids and (n,d,v['group'],v['lang'],v['model'],int(v['dup']))==(int(r['n']),int(r['d']),int(r['group']),r['language'],r['model'],int(r['dup']))
        assert not table[i]
        for key in r:
            if key.endswith('_wrong'):
                method=key[:-6];err=int(r[key])
                calls=[int(r[method+'_w'+str(w)]) for w in W]
                table[i][method]=[err,*calls]
                if method=='strict':
                    assert err<=529*d//100
                for c,w in zip(calls,W):
                    assert (n+w)//(w+1) <= c <= n
                    if c>(n+w*err+w)//(w+1):
                        # Fixed origins follow the same copy phrase across a proposal.
                        # Their single-token errors are not an error bound for this replay.
                        assert method in ('first2','first8','first','last','source','near')
                        nongreedy[method]+=1
    assert set(table)==ids
    original=set(next(iter(table.values())))
    for r in read(RESULT/('cr-'+tag+'.csv.gz')):
        i=int(r['id']);v=rows[i]
        assert i in ids and (v['n'],v['d'])==(int(r['n']),int(r['d']))
        n,d=v['n'],v['d']
        for prefix,variable in (('paid_','g'),('free_','c')):
            key=prefix+r['method']
            assert key not in table[i]
            calls=[int(r[variable+str(w)]) for w in W]
            err=None if prefix=='paid_' else int(r['errors'])
            for c,w in zip(calls,W):
                limit=err if err is not None else (529*d//100)
                assert (n+w)//(w+1) <= c <= (n+w*limit+w)//(w+1)
                if err is None:
                    assert 0<=int(r['f'+str(w)])<=c
            table[i][key]=[err,*calls]
    methods=set(next(iter(table.values())))
    assert all(set(table[i])==methods for i in ids)
    assert len(original) in (10,16) or part=='dev'
    masks={'all':sorted(ids),'unique':sorted(i for i in ids if not rows[i]['dup']),
           'edited':sorted(i for i in ids if rows[i]['d']),
           'near':sorted(i for i in ids if 20*rows[i]['d']<=rows[i]['n'])}
    for suite in ('cq','cr'):
        for r in read(RESULT/(suite+'-'+tag+'.total.csv')):
            ii=masks[r['sample']];method=r['method']
            assert len(ii)==int(r['n'])
            assert sum(rows[i]['n'] for i in ii)==int(r['tokens'])
            assert sum(rows[i]['d'] for i in ii)==int(r['edits'])
            assert sum(rows[i]['d']==0 for i in ii)==int(r['copy'])
            for pos,k in enumerate(('errors','c8','c16','c32')):
                if r[k]:
                    assert sum(table[i][method][pos] for i in ii)==int(r[k])
            assert math.isclose(int(r['tokens'])/int(r['c16']),float(r['avg16']))
    print(tag,len(ids),'rows verified',len(methods),'methods',flush=True)
    return table,methods,masks,dict(nongreedy)


def paired(name,rows,table,methods,masks):
    cache={}
    contrasts={}
    def one(mask,method,ref,w,group):
        pos=1+W.index(w)
        if (mask,group) not in cache:
            ii=masks[mask]
            group_names=sorted(set(rows[i][group] for i in ii),key=(str if group=='group' else int))
            gi={g:k for k,g in enumerate(group_names)}
            m=len(gi)
            agg=np.asarray([gi[rows[i][group]] for i in ii])
            boot=np.random.default_rng(358383).multinomial(m,[1/m]*m,size=10000).astype(float)
            cache[mask,group]=(agg,boot,m)
        agg,boot,m=cache[mask,group]
        ii=masks[mask]
        a=np.array([table[i][method][pos] for i in ii],dtype=int)
        b=np.array([table[i][ref][pos] for i in ii],dtype=int)
        x=np.bincount(agg,weights=a)
        y=np.bincount(agg,weights=b)
        draws=100*(1-(boot@x)/(boot@y))
        lo,hi=np.percentile(draws,[2.5,97.5])
        return dict(n=len(ii),groups=m,calls=int(x.sum()),baseline=int(y.sum()),
             saving=float(100*(1-x.sum()/y.sum())),lo=float(lo),hi=float(hi),
             mean_group=float((100*(1-x/y)).mean()),wins=int((a<b).sum()),loss=int((a>b).sum()),
             groupwins=int((x<y).sum()),grouploss=int((x>y).sum()),worst=int((a-b).max()),best=int((a-b).min()))
    checked=0
    for suite in ('cq','cr'):
        for r in read(RESULT/(suite+'-'+name+'-held.paired.csv')):
            actual=one(r['sample'],r['method'],r['ref'],int(r['width']),'group')
            for k,v in actual.items():
                assert abs(float(r[k])-v)<1e-8,(name,suite,r['method'],r['ref'],k,r[k],v)
            checked+=1
            if r['method']=='paid_learn2' and r['ref'] in ('first','last','strict','free_backoff','paid_backoff','free_learn2') and r['width']=='16':
                contrasts[r['sample']+'-'+r['ref']]=actual
    # Grouping by exact shared source components. Component labels can be permuted.
    for r in read(RESULT/'cr-source-components.csv'):
        if r['dataset']!=name:
            continue
        actual=one('all',r['method'],r['ref'],16,'component')
        for k,v in actual.items():
            if k not in ('lo','hi'):
                assert abs(float(r[k])-v)<1e-8
        checked+=1
        if r['method']=='paid_learn2':
            contrasts['component-'+r['ref']]=actual
    print(name,'paired checks',checked,flush=True)
    return dict(paired_rows=checked,w16=contrasts)


def sensitivity(name,rows,table,shared_targets):
    # Additional comparisons grouped by task components. No new method selection.
    cmp=('paid_learn2','free_backoff')
    held=[i for i in table if rows[i]['split']=='held']
    groups=defaultdict(list)
    for i in held:
        groups[rows[i]['component']].append(i)
    rng=np.random.default_rng(611997)
    out={}
    sets={
        'all':held,
        'target_unseen_in_both_dev':[i for i in held if rows[i]['ht'] not in shared_targets],
        'nontrivial_edit':[i for i in held if rows[i]['d']>0 and rows[i]['n']>=32],
    }
    for case,ii in sets.items():
        comp=sorted(set(rows[i]['component'] for i in ii))
        idx={g:t for t,g in enumerate(comp)}
        x=np.zeros((len(comp),len(cmp)))
        for i in ii:
            x[idx[rows[i]['component']]]+=[table[i][method][2] for method in cmp]
        a,b=x.T
        # Sensitivity to individual tasks and chance sign assignments.
        delta=b-a
        core=100*(1-a.sum()/b.sum())
        loo=100*(1-(a.sum()-a)/(b.sum()-b))
        wins=int((delta>0).sum());loss=int((delta<0).sum());m=wins+loss
        sign=min(1.,2*sum(math.comb(m,j) for j in range(min(wins,loss)+1))/2**m)
        draws=0
        for _ in range(20):
            flips=2*rng.integers(0,2,(5000,len(x)),dtype=np.int8)-1
            draws+=int((abs(flips@delta)>=abs(delta.sum())).sum())
        out[case]=dict(n=len(ii),components=len(comp),wins=wins,loss=loss,
            saving=float(core),median_group_pct=float(np.median(100*delta/b)),
            leave_one_out_min=float(loo.min()),leave_one_out_max=float(loo.max()),
            exact_two_sided_sign_p=sign,paired_random_sign_p=(draws+1)/100001.)
    return out


if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    confirm_dp()
    path=Path('../cache/Qwen2.5-0.5B-Instruct/tokenizer.json')
    if not path.exists():
        path=CACHE/'tokenizer.json'
    assert digest(path.read_bytes())=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    t=Tokenizer.from_file(str(path));t.no_padding();t.no_truncation()
    data={name:clean(name,t) for name in SOURCE}
    results={}
    dev_x=set().union(*(k['dev_x'] for _,k,_ in data.values()))
    dev_y=set().union(*(k['dev_y'] for _,k,_ in data.values()))
    for name,(rows,keys,stats) in data.items():
        stats.update(shared_sources_both_dev=len(dev_x&keys['held_x']),
                     held_target_also_in_dev=len(dev_y&keys['held_y']))
        results[name]=dict(split=stats)
        for part in ('dev','held'):
            table,methods,masks,nongreedy=collect(name,part,rows)
            results[name]['fixed_origin_outside_online_bound_'+part]=nongreedy
            if part=='held':
                results[name].update(paired(name,rows,table,methods,masks))
                results[name]['sensitivity']=sensitivity(name,rows,table,dev_y)
    Path('review_edits.json').write_text(json.dumps(results,indent=2)+'\n')
