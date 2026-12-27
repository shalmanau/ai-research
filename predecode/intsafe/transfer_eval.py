"""CPU-only statistical audit of DC (exact), DD (science answers), DE (information).
No dependency other than the Python standard library. Run at predecode's root.
"""
from pathlib import Path
import math,sys,statistics as S,random,json,gzip
from collections import Counter
from intsafe.consistency_eval import check_block,dump,interval,pair
def load(path):
    d=json.loads(gzip.decompress(Path(path).read_bytes()))
    assert d['complete'] and d['flag']
    assert len(d['runs'])==d['count']==len({r['document'] for r in d['runs']})
    return d
def boot(a,b,n=5000):
    assert len(a)==len(b) and min(b)>0
    rng=random.Random(27879)
    def draw():
        seq=rng.choices(range(len(a)),k=len(a))
        return sum(a[i] for i in seq)/sum(b[i] for i in seq)
    x=sorted(draw() for i in range(n))
    return '[%.3f,%.3f]'%(x[int(n*.025)],x[int(n*.975)])
def dc(d,meta):
    rows=[];stats=[];grouped={}
    for r in d['runs']:
        assert len(r['serial'])==len(r['reference'])==8
        assert set(r['order'])==set(r['arms']) and len(r['order'])==len(r['arms'])
        for key,z in r['arms'].items():
            fields=check_block(r,z,set(d['special']))
            assert (z['kv_changed']==0)==(z['kv']==r['kv'])
            assert (z['logit_changed']==0)==(fields['identical']==8)
            assert (z['cross_logit_changed']==0)==(not fields['eight_drift'])
            assert 0<=z['kv_changed']<=z['kv_count'] and 0<=z['logit_changed']<=z['logit_count']
            assert z['cross_kv_count']*40==z['kv_count']*33
            assert z['kv_count']%40==0
            c={k:z[k] for k in ('kv_changed','logit_changed','cross_kv_changed','cross_logit_changed','logit_count')}
            c.update(new_kv_count=z['kv_count']//5)
            assert c['kv_changed']<=c['new_kv_count']
            y=dict(**meta,document=r['document'],arm=key,**fields,**c)
            rows.append(y);grouped.setdefault(key,[]).append(y)
    for key,seq in grouped.items():
        def a(k):return [r[k] for r in seq]
        def t(k):return sum(a(k))
        n=len(seq)
        fields={k:t(k) for k in ('reject','bonus_wrong','bonus_only','eight_flip','eight_drift','positions_over_1e3','identical','tied','eight_special',
                                  'kv_changed','logit_changed','cross_kv_changed','cross_logit_changed','logit_count','new_kv_count','block_t','serial_t')}
        both=[r for r in seq if r['eight_special']==0];orig=[x['reject'] for x in grouped['base']]
        stats.append(dict(**meta,arm=key,n=n,**fields,reject_ci=interval(t('reject'),n),max_linf=max(a('max_drift')),
                          n_ordinary=len(both),reject_ordinary=sum(r['reject'] for r in both),calls=n,ref_calls=8*n,
                          relative=t('serial_t')/t('block_t'),relative_ci=boot(a('serial_t'),a('block_t')),
                          median_ratio=S.median(u/v for u,v in zip(a('serial_t'),a('block_t'))),
                          **pair(orig,a('reject'))))
        print(key,n,'reject+bonus-only',fields['reject'],fields['bonus_only'],'logits',t('logit_changed'),'/',t('logit_count'),
              'KV',t('kv_changed'),'/',t('new_kv_count'),'max',stats[-1]['max_linf'],'serial/block',round(stats[-1]['relative'],3),stats[-1]['relative_ci'])
    return rows,stats
def dd(d,meta):
    a,r,b,c=d['tokens'];letters=d['letters'];alphabet='ABCD'
    rows=[];stats=[];groups={}
    assert len(set(letters))==4
    def answer(q):
        ix=max(range(4),key=q['logits'].__getitem__)
        assert q['letter']==alphabet[ix]
        if q['raw']['token'] in letters:assert letters[ix]==q['raw']['token']
        return alphabet[ix]
    for v in d['runs']:
        gt=v['gold'];base=answer(v['answer'])
        assert gt in list(alphabet)
        for key,w in v['arms'].items():
            x,y=w['trials']
            assert x['guess']==b and y['guess']==c and r not in (b,c)
            same=x['kv']==y['kv']
            assert same==w['same_kv']
            assert all((t['kv']==v['kv'])==(not t['cells']) for t in (x,y))
            el=x['pred']['token']==y['pred']['token']==v['serial']['token']==r
            assert el==w['eligible']
            z=dict(**meta,document=v['document'],arm=key,gold=gt,ref=base,eligible=int(el),serial_is=int(v['serial']['token']==r),
                   same_kv=int(same),clean_kv=int(v['kv']==x['kv']==y['kv']),
                   clean_first=int(all(q['pred']['hash']==v['serial']['hash'] for q in (x,y))))
            if el:
                u,j=x['post'],y['post'];left,right=answer(u),answer(j)
                diff=left!=right;raw=u['raw']['token']!=j['raw']['token']
                assert (raw,diff)==(w['raw'],w['diff'])
                if raw or diff:
                    assert w['checks']==[[k['raw']['hash'],v['answer']['raw']['hash']] for k in (j,u)]
                both=u['raw']['token'] in letters and j['raw']['token'] in letters
                z.update(left=left,right=right,diff=int(diff),raw=int(raw),both_letters=int(both),natural_diff=int(both and raw),
                         equal_correct=int((left==gt)==(right==gt)),correct_ref=int(base==gt),correct_left=int(left==gt),correct_right=int(right==gt),
                         changed_score=int(u['raw']['hash']!=j['raw']['hash']),unchanged=int(v['answer']['raw']['hash']==u['raw']['hash']==j['raw']['hash']),
                         tie=int(min(u['gap'],j['gap'])==0),min_gap=min(u['gap'],j['gap']))
            groups.setdefault(key,[]).append(z);rows.append(z)
    for key,seq in groups.items():
        def yes(k):return sum(r[k] for r in seq)
        ok=[r for r in seq if r['eligible']];n=len(ok)
        def eligible(k):return sum(r[k] for r in ok)
        print(key,len(seq),'serial_is',yes('serial_is'),'eligible',n,'letter_diff',eligible('diff'),'grading_diff',n-eligible('equal_correct'),
              'raw',eligible('raw'),'raw_both_letters',eligible('both_letters'),'raw_letter_diff',eligible('natural_diff'),
              'correct',*[eligible('correct_'+a) for a in ('ref','left','right')])
        stats.append(dict(**meta,arm=key,n=len(seq),eligible=n,serial_is=yes('serial_is'),same_kv=yes('same_kv'),clean_kv=yes('clean_kv'),
                          clean_first=yes('clean_first'),changed_grading=n-eligible('equal_correct'),letter_ci=interval(eligible('diff'),n),
                          letters_ref='|'.join(str(sum(r['ref']==s for r in ok)) for s in alphabet),
                          passed=int(n>=128 and eligible('diff')>=n*.05),
                          **{k:eligible(k) for k in ['diff','raw','both_letters','natural_diff','tie','correct_ref','correct_left','correct_right','changed_score','unchanged']}))
    return rows,stats
def entropy(values):
    hist=Counter(values);n=len(values)
    if n==0:return 0,0.,0.
    return len(hist),sum((k/n)*math.log2(n/k) for k in hist.values()),1-max(hist.values())/n
def de(d,meta):
    rows=[];stats=[]
    assert len(d['candidates'])==len(set(d['candidates']))==32
    for v in d['runs']:
        assert [q['b'] for q in v['offers']]==d['candidates']
        good=[]
        for q in v['offers']:
            assert q['eligible']==(q['b']!=v['r'] and q['pred']['token']==v['r'])
            if q['eligible']:
                assert len(q['next'])==len(q['visible'])==len(q['raw'])==8
                good.append(q)
        look={q['b']:q for q in good}
        assert len(v['checks'])==min(len(good),3)
        for p in v['checks']:
            q=look[p['b']]
            assert p['kv']==q['kv'] and p['outputs']==[u['hash'] for u in q['next']]
            assert p['repaired']==[u['hash'] for u in v['ref']]
        for depth in (1,2,4,8):
            seq=[q['visible'][depth-1] for q in good]
            choices,bits,risk=entropy(seq)
            marks=len(set(tuple(z['token'] for z in q['next'][:depth]) for q in good))
            raw=len(set(q['raw'][depth-1] for q in good))
            eos=sum(any(z['token'] in d['eos'] for z in q['next'][:depth]) for q in good)
            prefix_eos=int(any(t in d['eos'] for t in (v['a'],v['r'])))
            assert choices<=marks and raw<=marks
            rows.append(dict(**meta,document=v['document'],depth=depth,eligible=len(good),visible=choices,raw=raw,
                             token_ids=marks,bits=bits,log2_count=math.log2(choices) if choices else 0,
                             optimal_error=risk,eos=eos,prefix_eos=prefix_eos,checks=len(v['checks']),
                             distinct_kv=len({q['kv'] for q in good}),min_tie=sum(min(z['gap'] for z in q['next'][:depth])==0 for q in good)))
    for depth in (1,2,4,8):
        group=[q for q in rows if q['depth']==depth]
        ok=[q for q in group if q['eligible']>=16]
        if not ok:continue
        def seq(k):return [v[k] for v in ok]
        bins=Counter(seq('visible'))
        v=dict(**meta,n=len(group),eligible=len(ok),depth=depth,median=S.median(seq('visible')),max=max(seq('visible')),at_least_4=sum(z>=4 for z in seq('visible')),
               at_least_8=sum(z>=8 for z in seq('visible')),mean_bits=S.mean(seq('bits')),mean_risk=S.mean(seq('optimal_error')),
               passed=int(depth==8 and sum(z>=4 for z in seq('visible'))>=len(ok)/2 and max(seq('visible'))>=8),
               histogram=' '.join(str(i)+'x'+str(j) for i,j in sorted(bins.items())),eos=sum(seq('eos')),prefix_eos=sum(seq('prefix_eos')),
               valid=sum(seq('eligible')),checks=sum(seq('checks')),ties=sum(seq('min_tie')))
        stats.append(v)
        print('depth',depth,'eligible',len(ok),'median',v['median'],'max',v['max'],'>=4',v['at_least_4'],'>=8',v['at_least_8'],
              'risk',round(v['mean_risk'],4),'bits',round(v['mean_bits'],4),'hist',v['histogram'])
    return rows,stats
def main(files):
    summaries={};documents={}
    for p in sorted(map(Path,files)):
        d=load(p)
        k=p.name[:2]
        print(k,p)
        m=dict(file=p.parent.name+'/'+p.name,model=d['tag'],host=d['cpu']['model'],threads=d['threads'],version=d['version'])
        rows,stats=dict(dc=dc,dd=dd,de=de)[k](d,m)
        documents.setdefault(k,[]).extend(rows);summaries.setdefault(k,[]).extend(stats)
    out=Path('results');out.mkdir(exist_ok=True)
    for k in summaries:
        dump(out/(k+'-summary.csv'),summaries[k]);dump(out/(k+'-documents.csv'),documents[k])
if __name__=='__main__':main(sys.argv[1:] or [f for k in ('dc','dd','de') for f in sorted(Path('data').glob('*/'+k+'-*.json.gz'))])
