"""Recompute DO using plain Python. Run from predecode/ with python -m intsafe.exam_eval."""
import json,gzip,math
from pathlib import Path
from collections import Counter
from intsafe.consistency_eval import dump

def audit():
    docs=[]
    headers=set()
    for lo in range(69,85,4):
        path=Path(f'data/dolocal/do-{lo}.json.gz')
        d=json.loads(gzip.decompress(path.read_bytes()))
        assert d['complete'] and d['start']==lo and d['stop']==lo+4 and len(d['runs'])==64
        assert d['threads']==1 and d['flags']
        headers.add(tuple(str(d[key]) for key in ('patch','base','data','letters','tail','version')))
        assert len(d['letters'])==len(set(d['letters']))==4
        letters=dict(zip(d['letters'],'ABCD'))
        for offset,row in enumerate(d['runs']):
            i=offset%16
            assert row['length']==lo+1+offset//16 and row['index']==i
            assert row['gold'] in letters.values() and len(row['digest'])==64
            arms=row['arms']
            assert set(arms)=={'serial','base0','base1','local0','local1'}
            result={k:v for k,v in row.items() if k!='arms'}
            for key,arm in arms.items():
                if key!='serial':
                    flip=int(key[-1])
                    assert arm['slot']==i%8 and arm['group']==(i//8)^((i%2)&flip)
                    peers=[j for j in range(16) if j//8==i//8 and j!=i]
                    other=[j for j in range(16) if (j//8)^(j%2)==(i//8)^(i%2) and j!=i]
                    assert len(set(other)-set(peers))==4
                u=arm['logits']
                assert len(u)==4 and all(map(math.isfinite,u))
                best='ABCD'[u.index(max(u))]
                assert best==arm['letter'] and math.isclose(arm['gap'],max(u)-sorted(u)[-2],abs_tol=1e-10)
                raw=arm['raw']
                assert 0<=raw['token']<49152 and len(raw['hash'])==64
                if raw['token'] in letters:assert letters[raw['token']]==best
                for field,value in [('letter',best),('gap',arm['gap']),('token',raw['token']),('hash',raw['hash'])]:
                    result[key+'_'+field]=value
            docs.append(result)
    assert len(headers)==1 and len(docs)==len(set(r['document'] for r in docs))==len(set(r['digest'] for r in docs))==256
    assert Counter(r['length'] for r in docs)=={i:16 for i in range(70,86)}
    summary=[]
    for a,b in [('base0','base1'),('local0','local1'),('serial','base0'),('serial','local0'),('serial','base1'),('serial','local1')]:
        c=Counter();lengths=set()
        for row in docs:
            x,y=[row[k+'_letter'] for k in (a,b)]
            good=x==row['gold'];better=y==row['gold']
            p,q=[row[k+'_token'] for k in (a,b)]
            natural=p in letters and q in letters
            c['correct_a']+=good;c['correct_b']+=better
            c['letter_changed']+=x!=y;c['grade_changed']+=good!=better
            c['fixed']+=better and not good;c['broken']+=good and not better
            c['natural_a']+=p in letters;c['natural_b']+=q in letters
            c['natural_both']+=natural;c['grade_changed_both_natural']+=natural and good!=better
            c['raw_changed']+=p!=q;c['hash_changed']+=row[a+'_hash']!=row[b+'_hash']
            if good!=better:lengths.add(row['length'])
        assert c['grade_changed']==c['fixed']+c['broken'] and c['correct_a']+c['fixed']==c['correct_b']+c['broken']
        summary.append(dict(a=a,b=b,n=len(docs),**c,lengths_with_grade_change=len(lengths)))
    for row in summary:print(row)
    print('DO prespecified',summary[0]['grade_changed']>=5 and summary[1]['grade_changed']==summary[1]['hash_changed']==0)
    dump('results/do-documents.csv',docs);dump('results/do-summary.csv',summary)
if __name__=='__main__':audit()
