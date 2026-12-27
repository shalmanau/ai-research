"""Recompute same-policy score ratios and uncertainty with a stratified prompt bootstrap."""
from intsafe.consistency_eval import dump
from collections import Counter
import statistics as S
import json,gzip,math,sys,random
from pathlib import Path
import numpy as np
def bootstrap(rows,k,den):
    g=sorted(set(r['domain'] for r in rows))
    v=np.zeros((2,5000),dtype='f8')
    rng=np.random.default_rng(74471)
    for task in g:
        w=[r for r in rows if r['domain']==task]
        indices=rng.integers(len(w),size=(len(v[0]),len(w)))
        for j,key in enumerate((k,den)):
            ar=np.asarray([r[key] for r in w],dtype='f8')
            v[j]+=ar[indices].sum(-1)
    return list(np.quantile(v[0]/v[1],[.025,.975]))
def go(p):
    d=json.loads(gzip.decompress(Path(p).read_bytes()))
    assert d['complete'] and d['flag']
    assert len({(r['domain'],r['index']) for r in d['runs']})==d['count']
    assert d['count']==len(d['runs'])
    n=d['count']
    assert len({r['prompt_sha'] for r in d['runs']})==n
    assert len(set(Counter(r['domain'] for r in d['runs']).values()))==1
    key=dict(file=p.parent.name+'/'+p.name,model=d['tag'],version=d['version'],threads=d['threads'],host=d['cpu']['model'])
    docs=[];stats=[];positions=[]
    for r in d['runs']:
        assert 16<=r['length']<=320 and len(r['blocks'])==4
        for arm in r['blocks'][0]['arms']:
            before=r['digest'];x=r['first'];ended=x in d['eos'];ratios=[];tv=[];changed=[];secs=[];serial=[];kl=[];cache=[];flips=[];early=[];blocks=[];bits=[]
            for j,b in enumerate(r['blocks']):
                assert b['start']==x and len(b['serial'])==len(b['times'])==8
                a=b['arms'][arm];assert before==a['from_cache']
                assert (a['kv_changed']==0)==(a['kv']==b['expected'])
                before=a['kv'];cache.append(a['kv_changed']);secs.append(a['seconds']);serial.extend(b['times'])
                assert len(a['cells'])==8
                for t,(s,z) in enumerate(zip(b['serial'],a['cells'])):
                    x=s['observed']
                    assert x==z['observed'] and s['logprob']<=1e-8 and z['logprob']<=1e-8
                    assert (z['hash']==s['hash'])==(not z['changed'])
                    ratio=math.exp(z['logprob']-s['logprob'])
                    if not z['changed']:assert ratio==1 and s['token']==z['token'] and z['tv']==0
                    ratios.append(ratio);tv.append(z['tv']);changed.append(z['changed']);kl.append(z['kl'])
                    bits.append(a['vocab']);flips.append(int(s['token']!=z['token']))
                    if not ended:early.append(ratio)
                    ended=ended or x in d['eos']
                    positions.append(dict(**key,domain=r['domain'],index=r['index'],arm=arm,block=j,t=t,
                        ratio=ratio,tv=z['tv'],changed=z['changed'],flip=flips[-1],kl=z['kl']))
                blocks.append(sum(not .8<=q<=1.2 for q in ratios[-8:]))
            bad=sum(blocks)
            docs.append(dict(**key,domain=r['domain'],index=r['index'],arm=arm,length=r['length'],n=len(ratios),
                       outside=bad,natural=len(early),natural_outside=sum(not .8<=q<=1.2 for q in early),
                       low=sum(q<.8 for q in ratios),high=sum(q>1.2 for q in ratios),
                       affected=int(bool(bad)),max_ratio=max(ratios),min_ratio=min(ratios),
                       first=blocks[0],last=blocks[-1],mean_tv=S.mean(tv),mean_kl=S.mean(kl),flips=sum(flips),
                       different_vectors=sum(bool(y) for y in changed),logit_changed=sum(changed),
                       total_logits=sum(bits),cache_mismatch=sum(bool(y) for y in cache),
                       serial=sum(serial),time=sum(secs),prefill=r['prefill']))
    print(p,'n',n,'length',min(r['length'] for r in docs),max(r['length'] for r in docs),'init',d['setup']['init'])
    for arm in sorted(set(r['arm'] for r in docs)):
        w=[r for r in docs if r['arm']==arm]
        for task in ['all']+sorted(set(y['domain'] for y in w)):
            group=[r for r in w if task=='all' or r['domain']==task]
            def s(k):return sum(r[k] for r in group)
            def vals(k):return [r[k] for r in group]
            lo,hi=bootstrap(group,'outside','n');x,y=bootstrap(group,'serial','time')
            result=dict(**key,arm=arm,domain=task,prompts=len(group),
                        **{k:s(k) for k in ('n','natural','outside','natural_outside','low','high','affected','first','last','different_vectors','flips','logit_changed','total_logits','cache_mismatch','prefill','serial','time')},
                        mean_kl=S.mean(vals('mean_kl')),mean_tv=S.mean(vals('mean_tv')),init=d['setup']['init'],
                        relative=s('serial')/s('time'),speed_low=x,speed_high=y,outside_lo=lo,outside_hi=hi,
                        low_ratio=min(vals('min_ratio')),high_ratio=max(vals('max_ratio')))
            stats.append(result)
            if task=='all':
                print(arm,'outside',s('outside'),'/',s('n'), '%.3f %.3f'%(lo,hi),'to eos',s('natural_outside'),'/',s('natural'),
                      'prompts',s('affected'),'argmax',s('flips'),'logits',s('logit_changed'),s('total_logits'),'cache',s('cache_mismatch'),
                      'seconds',round(s('time'),2),'vs',round(s('serial'),2),'relative %.2f [%.2f %.2f]'%(result['relative'],x,y))
    return docs,stats,positions
def main(files):
    out=Path('results');out.mkdir(exist_ok=True)
    records=[go(Path(p)) for p in files]
    for name,i in (('documents',0),('summary',1),('positions',2)):
        dump(out/('df-'+name+'.csv'),[r for rec in records for r in rec[i]])
if __name__=='__main__':main(sys.argv[1:] or sorted(Path('data').glob('df*/df-*.json.gz')))
