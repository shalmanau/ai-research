"""One greedy answer in the full vocabulary; no answer lengths are sent to the model."""
from terminal_eval import *
import string
@t.inference_mode()
def evaluate_books(c,models,folder):
    rows=json.loads((CACHE/'cbt_cases.json').read_text())
    firstchar=t.tensor([not (TOK.decode([i]) or ' ')[0].isalnum() for i in range(V)])
    for tag in ('original','changed'):
        tic=time.monotonic()
        cases=sorted((r for r in rows if r['kind']==tag),key=lambda r:(len(r['y']),r['doc']))
        out=defaultdict(list)
        for start in range(0,len(cases),12):
            batch=cases[start:start+12]
            n=len(batch)
            q=t.tensor([len(r['x'])-1 for r in batch])
            lengths=t.tensor([len(r['y']) for r in batch])
            L=int((q+1+lengths).max());w=int(lengths.max())
            x=t.zeros((n,L),dtype=t.long)
            y=t.zeros((n,w),dtype=t.long)
            for i,r in enumerate(batch):
                ids=r['x']+r['y']
                x[i,:len(ids)]=t.tensor(ids)
                y[i,:len(r['y'])]=t.tensor(r['y'])
            h=c.before(x)
            idx=t.minimum(q[:,None]+t.arange(w+1)[None],(q+lengths)[:,None])
            valid=t.arange(w)[None]<lengths[:,None]
            for name,m in models.items():
                lp,_,_=m(h,x,idx)
                pred=lp.argmax(-1)
                # With a causal mask, teacher forcing is identical to greedy decoding
                # until the first error. A correct prefix also needs a word boundary.
                boundary=firstchar[takeh(pred,lengths)]
                exact=((pred[:,:-1]==y)|~valid).all(1)&boundary
                loss=-lp[:,:-1].gather(2,y[:,:,None]).squeeze(2)
                out[name].append(dict(doc=t.tensor([r['doc'] for r in batch]),book=t.tensor([r['book'] for r in batch]),
                            location=t.tensor([r['location'] for r in batch]),tokens=lengths,guess=pred[:,0],
                            answer=y[:,0],first=(pred[:,0]==y[:,0]),correct=exact,nll=(loss*valid).sum(1)))
        results={}
        for name,tab in out.items():
            r=join(tab)
            r=take(r,np.argsort(r['doc']))
            np.savez_compressed(folder/f'{name}-cbt-{tag}.npz',**r)
            stats=dict(n=len(r['doc']),exact=float(r['correct'].mean()),first=float(r['first'].mean()),
                       nll=float(r['nll'].sum()/r['tokens'].sum()),
                       by_book={str(b):float(r['correct'][r['book']==b].mean()) for b in sorted(set(r['book']))})
            results[name]=stats
            print('cbt',tag,name,stats,flush=True)
        write_json(folder/f'summary-cbt-{tag}.json',results)
        print('elapsed books',tag,round(time.monotonic()-tic,2),flush=True)
