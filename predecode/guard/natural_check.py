"""Independent text/character implementation of the primary CE comparison and breakdown by repetition.
Each token becomes a Unicode code point, even when it is a whitespace or a special token.
"""
import csv,gzip,sys,os,random,hashlib,time
from pathlib import Path
from collections import Counter
import numpy as np
from guard.certificate import Guard,spine,unspine,verify
from guard.cliff import safe_chain
from guard.crosscheck import records
EOS=(151643,151645)
def textlookup(z,cursor,w,n=2):
    while n>0:
        q=z[cursor-n:cursor]
        j=z.find(q,0,cursor-1) if cursor>n else -1
        if j>=0:
            s=z[j+n:min(cursor,j+n+w)]
            for e in EOS:s=s.split(chr(e),1)[0]
            return tuple(map(ord,s))
        n-=1
    return ()
def check(p,y,reference,transform=None):
    a=''.join(map(chr,p+y));k=len(p);n=len(y)
    def base(u):
        return spine(textlookup(a,k+len(u),10))
    def plain(w):
        i=0;ends=[]
        while i<n:
            q=textlookup(a,k+i,w)
            last=i
            i+=len(verify(spine(q),y[i:i+w+1],EOS))
            ends.append(i)
        return ends
    u=plain(10);v=plain(11)
    assert (len(u),len(v))==(int(reference['base']),int(reference['wide']))
    z=np.arange(1,n+1)
    gap=np.searchsorted(v,z)-np.searchsorted(u,z)
    assert int(max(0,gap.max()))==int(reference['gap'])
    assert int((gap>0).sum())==int(reference['affected'])
    probe=set()
    if gap.max()>0:
        when=int(np.nonzero(gap>0)[0][0])
        probe.add(when)
        assert when+1==int(reference['loss_at'])
    g=Guard(base,11,n+20,initial=0,cap=None,eos=EOS)
    forced=0
    while not g.closed:
        i=len(g.y)
        q=spine(textlookup(a,k+i,11))
        plan=g.plan(safe_chain(g,q))
        if plan!=q:forced+=1;probe.add(i)
        out=verify(plan,y[i:i+12],EOS)
        g.commit(out,stop=i+len(out)==n)
    assert (g.verified,forced)==(int(reference['guard']),int(reference['repairs']))
    assert g.ref_ends==u and g.y==y
    if transform is not None:
        probe.update([0,n//2,n-1])
        for i in sorted(probe)[:12]:
            for w in (10,11):transform(p+y[:i],w,textlookup(a,k+i,w))
    return len(probe)
def read(part):
    m={}
    with gzip.open('results/ce-'+part+'.csv.gz','rt') as f:
        # Primary line is always index 12 of every 40 rows (checked by natural.py).
        head=next(f).strip().split(',')
        for i,line in enumerate(f):
            if i%40!=12:continue
            r=dict(zip(head,line.rstrip().split(',')))
            assert (r['tie'],r['cap'],r['w'])==('first','2','10')
            assert r['id'] not in m
            m[r['id']]=r
    return m
def repetition(y):
    # A strict high-repetition indicator and a wider sensitivity analysis.
    # No label or recovery threshold was selected on one of these subgroups.
    n=len(y);z=''.join(map(chr,y))
    if n<8:return 1.,False
    a=len({z[j:j+8] for j in range(n-7)})/(n-7)
    if a==1.:return a,False
    # Compare exact copies of a consecutive 32-token block, lag 1 to 64.
    prior={}
    for i in range(n-31):
        f=z[i:i+32];j=prior.get(f)
        if j is not None and i-j<=64:return a,True
        prior[f]=i
    return a,False
def detailed(parts,check_n=18,with_transformers=False):
    tr=None;counter=0
    if with_transformers:
        os.environ.update(USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1')
        import torch
        from transformers.generation.candidate_generator import PromptLookupCandidateGenerator
        torch.set_num_threads(1)
        def tr(p,w,q):
            nonlocal counter
            cand=PromptLookupCandidateGenerator(eos_token_id=torch.tensor(EOS),num_output_tokens=w,
                max_matching_ngram_size=2,max_length=len(p)+w+1)
            raw=cand.get_candidates(torch.tensor([p]))[0]
            assert tuple(raw[0,len(p):].tolist())==q
            counter+=1
    rows=[]
    for part in parts:
        scores=read(part)
        chosen=set(random.Random(480416).sample(sorted(scores),min(check_n,len(scores))))
        chosen.update(sorted(scores,key=lambda a:int(scores[a]['gap']),reverse=True)[:5])
        selected=[]
        for tag,i,p,y in records(part):
            r=scores[i];n=int(r['tokens']);y=y[:n]
            assert n>0 and not set(y[:-1]).intersection(EOS)
            if i in chosen:check(p,y,r,tr)
            distinct,repeat=repetition(y)
            selected.append(dict(id=i,task=tag,n=n,terminal=int(y[-1] in EOS),unique8=distinct,cycle=int(repeat),
                gap=int(r['gap']),final=int(r['wide'])-int(r['base']),guard=int(r['guard'])-int(r['base']),
                base=int(r['base']),wide=int(r['wide']),safe=int(r['guard'])))
        print('independent CE cross-check',part,len(chosen),'HF candidates cumulative',counter,flush=True)
        for group,fun in [
            ('all',lambda r:True),('has_eos',lambda r:r['terminal']),('no_eos',lambda r:not r['terminal']),
            ('under_512',lambda r:r['n']<=512),('under_2048',lambda r:r['n']<=2048),
            ('no_short_cycle',lambda r:not r['cycle']),('diverse',lambda r:r['unique8']>=.90),
            ('diverse_short',lambda r:r['unique8']>=.90 and r['n']<=2048),
            ('diverse_stop',lambda r:r['unique8']>=.90 and r['terminal'])]:
            r=[x for x in selected if fun(x)]
            if not r:continue
            d=dict(source=part,group=group,n=len(r),tokens=sum(x['n'] for x in r),
                prefix=sum(x['gap']>0 for x in r),worst_prefix=max(x['gap'] for x in r),
                final=sum(x['final']>0 for x in r),more_ten=sum(x['final']>10 for x in r),
                worst_final=max(x['final'] for x in r),saved=sum(x['final']<0 for x in r),
                guard_losses=sum(x['guard']>0 for x in r),calls=sum(x['base'] for x in r),
                wide=sum(x['wide'] for x in r),safe=sum(x['safe'] for x in r))
            rows.append(d)
            print(part,group,d['n'],d['prefix'],d['final'],d['worst_final'],flush=True)
        with gzip.GzipFile(filename='results/ce-'+part+'-diag.csv.gz',mode='wb',mtime=0) as f:
            import io
            with io.TextIOWrapper(f,encoding='utf-8') as fd:
                z=csv.DictWriter(fd,fieldnames=selected[0]);z.writeheader();z.writerows(selected)
    with Path('results/ce-sensitivity.csv').open('w') as f:
        z=csv.DictWriter(f,fieldnames=rows[0]);z.writeheader();z.writerows(rows)
if __name__=='__main__':detailed([s for s in sys.argv[1:] if not s.startswith('-')],with_transformers='--hf' in sys.argv)
