"""Independent, standard-library audit of CZ, DA and DB raw result files.

Run at predecode/: python -m intsafe.consistency_eval data/{czlocal,dalocal,dblocal}/*.json.gz
No network, weights, optional plotting tools or ONNX runtime required.
"""
import csv,gzip,hashlib,json,math,sys,statistics
from pathlib import Path
from collections import Counter
def get(path):
    d=json.loads(gzip.decompress(Path(path).read_bytes()))
    assert d['complete'] and len(d['runs'])==d['count']
    assert len(set(q['document'] for q in d['runs']))==len(d['runs'])
    assert all(len(q['digest'])==len(q['ids_digest'])==64 for q in d['runs'])
    assert d['start']==32 and d['flag']
    return d
def interval(k,n):
    if not n:return ''
    p=k/n;z=1.959963984540054
    c=(k+z*z/2)/(n+z*z);h=z*math.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
    return '[%.2f,%.2f]'%(100*max(0,c-h),100*min(1,c+h))
def pair(a,b):
    assert len(a)==len(b)
    off=sum(x and not y for x,y in zip(a,b))
    on=sum(y and not x for x,y in zip(a,b))
    n=on+off
    exact=min(1,2*sum(math.comb(n,i) for i in range(min(off,on)+1))/(2**n))
    return dict(removed=off,added=on,exact_p=round(exact,100))
def dump(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,'w') as f:
        out=csv.DictWriter(f,fieldnames=keys);out.writeheader();out.writerows(rows)
def special(values,ban):return int(any(v in ban for v in values))
def row(r):
    return dict(document=r['document'],current=r['a'],state=r['digest'])
def check_fork(r,key,ban):
    q=r['arms'][key]['two'];out=q['outputs']
    xs=[x['candidate'] for x in out];ys=[x['token'] for x in out]
    assert xs==r['candidates'] and len(set(xs))==3
    assert xs[0]==r['serial'][0]['token']
    f=dict(zip(xs,ys));fixed=sorted(x for x in xs if f[x]==x)
    cycles=sorted([x,f[x]] for x in xs if x<f[x] and f.get(f[x])==x)
    assert fixed==q['fixed'] and cycles==q['cycles']
    if q['repeated'] is not None:assert q['repeated']==[x['hash'] for x in out[::-1]]
    witness=set(fixed if len(fixed)>1 else [])|set(y for pair in cycles for y in pair)
    if witness:assert q['repeated'] is not None
    gap=min((x['gap'] for x in out if x['candidate'] in witness),default=None)
    return dict(two_flip=int(len(set(ys))>1),two_drift=int(len(set(z['hash'] for z in out))>1),
                two_double=int(len(fixed)>1),two_cycle=int(bool(cycles)),two_tied=int(any(x['gap']==0 for x in out)),
                two_witness_gap=gap,first_wrong=int(xs[0]!=ys[0]),two_t=sum(q['seconds'])/3,
                two_any_vs_serial=int(any(y!=xs[0] for y in ys)),
                two_special=special([r['a']]+xs+ys,ban),two_calls=len(xs))
def check_block(r,q,ban):
    tr=q['oracle'];alt=q['alternative'];ser=r['serial']
    assert len(tr)==len(ser)==8
    mismatch=[x['token']!=y['token'] for x,y in zip(tr,ser)]
    i=next((k+1 for k,v in enumerate(mismatch[:7]) if v),0)
    return dict(eight_flip=int(alt['token']!=tr[0]['token']),eight_drift=int(alt['hash']!=tr[0]['hash']),
                eight_linf=alt['linf'],eight_tv=alt['tv'],reject=int(i>0),first=i,
                bonus_wrong=int(mismatch[-1]),bonus_only=int(not i and mismatch[-1]),
                positions_bad=sum(mismatch),max_drift=max(x['linf'] for x in tr),
                positions_over_1e3=sum(x['linf']>1e-3 for x in tr),
                identical=sum(x['hash']==y['hash'] for x,y in zip(tr,ser)),
                tied=int(any(x['gap']==0 for x in tr+ser)),eight_special=special([r['a']]+[x['token'] for x in ser+tr],ban),
                block_t=q['seconds'],serial_t=sum(r['reference']))
def reject(r,key,ban):
    p=r['arms'][key];u,v=p['trials'];a,b,c,t=r['a'],r['b'],r['c'],r['r']
    assert t==r['serial']['token'] and (u['query'],v['query'])==(b,c) and len({t,b,c})==3
    ok=t==u['pred']['token']==v['pred']['token']
    k=p['retained'];assert ok==p['eligible'] and k['length']==33
    assert k['changed']==sum(k['layers'])
    assert bool(k['changed'])==(u['kv']!=v['kv'])==(k['first'] is not None)
    for m,delta in zip([u,v],p['from_clean']):assert bool(delta)==(m['kv']!=r['clean'])
    res=dict(eligible=int(ok),cache=int(u['kv']!=v['kv']),cells=k['changed'],layer=k['first'],
             both_clean=int(not any(p['from_clean'])),proposal_t=(u['time']+v['time'])/2,recompute_t=r['times'][1],
             db_special=special([a,b,c,t],ban),shared_flip=int(u['pred']['token']!=v['pred']['token']),
             changed=0,steps=0,first_flip=0,step_drift=0,tie=int(min(u['pred']['gap'],v['pred']['gap'])==0))
    if not ok:
        assert 'steps' not in p
        return res
    assert len(p['reset'])==2 and p['reset'][0]==p['reset'][1]
    steps=p['steps'];x=t
    for j,s in enumerate(steps):
        assert s['word']==x
        x=s['left']['token'];y=s['right']['token']
        if x!=y:assert j==len(steps)-1
        if special([x,y],ban):res['db_special']=1
        if min(s['left']['gap'],s['right']['gap'])==0:res['tie']=1
        if u['kv']==v['kv']:assert s['left']['hash']==s['right']['hash']
    flip=x!=y
    assert flip==p['changed'] and 1<=len(steps)<=4
    if flip:
        rev=p['reversed']
        assert rev['tests']==[v['pred']['hash'],u['pred']['hash']]
        assert rev['kv']==[v['kv'],u['kv']]
        assert rev['out']==[[s['right']['hash'],s['left']['hash']] for s in steps]
        assert u['kv']!=v['kv']
    else:assert len(steps)==4
    s0=steps[0]
    res.update(changed=int(flip),steps=len(steps),first_flip=int(flip and len(steps)==1),
              step_drift=int(s0['left']['hash']!=s0['right']['hash']),orig_diff=int(s0['left']['hash']!=p['reset'][0]['hash']),
              margin=min(steps[-1][z]['gap'] for z in ['left','right']) if flip else None)
    return res
def witness(d):
    seen=set()
    for c in d['checks']:
        assert c['match'] and c['serial'] and c['row'] not in seen
        seen.add(c['row'])
        r=d['runs'][c['row']];q=r['arms']['base']['two']
        assert c['document']==r['document'] and c['data']['outputs'][::-1]==q['outputs']
        assert c['data']['repeated']==[x['hash'] for x in q['outputs']]
    return len(seen)
def analyze(files):
    out=Path('results');out.mkdir(exist_ok=True)
    stats=[];allrows=[];paired=[];files=sorted(map(Path,files))
    raw=[]
    for f in files:
        if '-pilot' in f.name:continue
        d=get(f);r=d['runs'][0]
        typ='da' if 'ragged' in r else ('db' if 'clean' in r else 'cz')
        raw.append((f,d,typ))
    for f,d,typ in raw:
        host=d['cpu']['model'];net=d['tag']
        title=f.parent.name+'/'+f.name
        meta=dict(file=title,kind=typ,model=net,host=host,version=d['version'],threads=d['threads'])
        refr=[z for _,z,t in raw if t=='cz' and z['cpu']==d['cpu'] and z['tag']==net and z['version']==d['version'] and z['threads']==d['threads']]
        ban=set((refr[0] if refr else d).get('special',d.get('extra_ids',[])))
        if refr:
            z=refr[0]
            assert z['model']==d['model']
            for r,old in zip(d['runs'],z['runs']):
                for k in ['a','document','ids_digest','digest']:assert r[k]==old[k]
                assert r['serial']==(old['serial'][0] if typ=='db' else old['serial'])
                if typ=='db':
                    assert [r[k] for k in 'rbc']==old['candidates']
                    for arm in r['arms']:
                        for u,v in zip(r['arms'][arm]['trials'],old['arms'][arm]['two']['outputs'][1:]):
                            assert u['pred']['hash']==v['hash'] and u['query']==v['candidate']
        checks=witness(d) if typ=='cz' else ''
        print(title,typ,len(d['runs']),'fresh',checks,'link',bool(refr))
        groups={}
        for r in d['runs']:
            for key in (['ragged'] if typ=='da' else r['arms']):
                fields={**meta,**row(r), 'arm':key}
                if typ=='db':fields.update(reject(r,key,ban))
                else:
                    if typ=='cz':fields.update(check_fork(r,key,ban))
                    e=r['ragged'] if typ=='da' else r['arms'][key]['eight']
                    fields.update(check_block(r,e,ban))
                allrows.append(fields);groups.setdefault(key,[]).append(fields)
        for key,rows in groups.items():
            n=len(rows)
            def vals(col,seq=None):return [r[col] for r in (rows if seq is None else seq)]
            def total(col,seq=None):return sum(vals(col,seq))
            rec=dict(**meta,arm=key,n=n,fresh=checks if key=='base' else '')
            metrics=[]
            if typ=='db':
                metrics.extend(['eligible','cache','both_clean','step_drift','changed','first_flip','db_special','tie'])
                ex=[r for r in rows if r['eligible'] and not r['db_special']]
                rec.update(median_cache_cells=statistics.median(vals('cells')),eligible_ordinary=len(ex),
                           changed_ordinary=total('changed',ex),
                           changed_by_step='|'.join(str(sum(r['changed'] and r['steps']==s for r in rows)) for s in range(1,5)),
                           min_changed_margin=min((r['margin'] for r in rows if r['changed']),default=None),
                           eligible_rate_ci=interval(total('changed'),total('eligible')),
                           extra_single_cost=sum(vals('recompute_t'))/sum(vals('proposal_t')))
            else:
                metrics.extend(['eight_flip','eight_drift','reject','bonus_wrong','bonus_only','positions_bad','identical','positions_over_1e3','tied','eight_special'])
                ex=[r for r in rows if not r['eight_special']]
                rec.update(n_ordinary=len(ex),reject_ordinary=total('reject',ex),eight_flip_ordinary=total('eight_flip',ex),
                           block_time=sum(vals('block_t')),serial_time=sum(vals('serial_t')),block_calls=n,ref_calls=8*n,
                           median_linf=statistics.median(vals('eight_linf')),median_tv=statistics.median(vals('eight_tv')),
                           position_hist='|'.join(str(vals('first').count(i)) for i in range(8)))
                if typ=='cz':
                    metrics.extend(['two_flip','two_drift','two_double','two_cycle','two_tied','first_wrong','two_any_vs_serial','two_special'])
                    ex=[r for r in rows if not r['two_special']]
                    rec.update(n2_ordinary=len(ex),double_ordinary=total('two_double',ex),cycle_ordinary=total('two_cycle',ex),
                               two_flip_ordinary=total('two_flip',ex),min_witness_gap=min((r['two_witness_gap'] for r in rows if r['two_witness_gap'] is not None),default=None))
            for col in metrics:
                rec[col]=total(col)
                if col in ('two_flip','eight_flip','reject','changed','two_double','two_cycle','cache'):
                    rec[col+'_ci']=interval(rec[col],n)
            stats.append(rec)
            show= ('eligible','cache','changed','changed_by_step','eligible_rate_ci','tie') if typ=='db' else (('two_double','two_cycle','two_flip','two_drift') if typ=='cz' else ())+('eight_flip','eight_drift','reject','positions_over_1e3','identical','bonus_only')
            print(key,n,*(k+'='+str(rec[k]) for k in show))
        if 'base' in groups and 'local' in groups:
            a,b=groups['base'],groups['local']
            assert vals('document',a)==vals('document',b)
            for k in (['cache','changed'] if typ=='db' else ['two_flip','two_drift','eight_flip','reject','two_double','two_cycle']):
                keep=[i for i in range(len(a)) if k!='changed' or (a[i]['eligible'] and b[i]['eligible'])]
                paired.append(dict(**meta,outcome=k,n=len(keep),**pair([a[i][k] for i in keep],[b[i][k] for i in keep])))
    dump(out/'decoder-audit.csv',stats);dump(out/'decoder-paired.csv',paired);dump(out/'decoder-documents.csv',allrows)
    print('audited',len(raw),'files',len(allrows),'arms x documents,',len(paired),'paired tests')
def main():
    files=sys.argv[1:] or [f for k in 'cz da db'.split() for f in sorted(Path('data').glob('*/'+k+'-*.json.gz')) if f.parent.name.startswith(k) or f.parent.name=='dbverify']
    analyze(files)
if __name__=='__main__':main()
