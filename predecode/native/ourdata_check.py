"""Independent check of rendered continuations, repeated rows and sample identity. No model needed."""
from ourdata import *
import collections
def assess():
    tok=tokenizer()
    path=Path('reports/native/ourdata')
    desc=json.loads((path/'contract.json').read_text())
    out={}
    for task in TASKS:
        ref=desc[task]
        raw=list(rows(task))
        assert sha(getset(task))==ref['parquet']
        examples,c=cases(tok,task);assert c==ref
        paired=set()
        both=produced=same=boundary=trailing=decoded_same=0
        groups=collections.defaultdict(list);folded=collections.defaultdict(list)
        for q in examples:
            if q.sample not in paired:
                paired.add(q.sample)
                doc=raw[q.sample]
                if task=='lambada':
                    simple=''.join(k for k in __import__('unicodedata').normalize('NFKC',doc['text']).casefold() if k.isalnum())
                    groups[doc['text']].append(int(q.sample))
                    folded[simple].append(int(q.sample))
            p,ans,correct=pairs(task,raw[q.sample])
            answer=ans[q.choice];mark=p.rstrip();suffix=p[len(mark):]+answer
            target=p+answer;assert mark+suffix==target and correct==q.label and q.cut==0
            decode=lambda ids:tok.decode(ids,skip_special_tokens=False)
            idx=q.sequence;whole=tok.encode(target,add_special_tokens=False).ids
            produced+=1
            if len(mark)!=len(p):trailing+=1
            if idx!=whole:boundary+=1
            if decode(idx)==decode(whole):decoded_same+=1
            if decode(idx)==target:both+=1
            if decode(idx[:q.prefix])==mark and decode(idx[q.prefix:])==suffix:same+=1
        assert produced==c['count']
        row=dict(count=produced,example_count=len(paired),trailing=trailing,boundary=boundary,whole=both,
                 reversible=decoded_same,each=same,duplicates=[q for q in groups.values() if len(q)>1],
                 normalized_duplicates=[q for q in folded.values() if len(q)>1])
        out[task]=row
        print(task,row,flush=True)
    (path/'roundtrip.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':assess()
