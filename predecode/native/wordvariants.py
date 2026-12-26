"""Independent book endings and identical-character interventions on the visible prefix."""
from wordsources import *
from longtexts import documents
from functools import lru_cache
import sys
def describe(rows):
    a=hashlib.sha256()
    for q in rows:
        a.update(np.asarray([q.i,q.n,q.length]+q.seq,'<i4').tobytes())
    return dict(count=len(rows),groups=len(set(r.group for r in rows)),digest=a.hexdigest(),predictions=sum(q.length for q in rows),
                single=sum(q.length==1 for q in rows),seen=sum(q.seen for q in rows),pieces=sum(len(q.seq) for q in rows))
def books(tok,target=16):
    raw,signature=documents('pg')
    assert len(raw)==100
    output=[];seen=set();rng=np.random.default_rng(411401)
    for book,text in enumerate(raw):
        # End a contiguous text at a pre-existing period, question or exclamation mark.
        # The target is the last two-or-more letter word. Do not select by capitalization or predictability.
        candidates=list(re.finditer(r' ([A-Za-z]{2,})(?=[.!?](?:[ "\t\n\r’”\u2014]|$))',text))
        chosen=[]
        for ix in rng.permutation(len(candidates)):
            q=candidates[ix];start=q.start()
            if start<768 or any(abs(start-x)<768 for x in chosen):continue
            chunk=text[start-768:start]
            ids=tok.encode(chunk,add_special_tokens=False).ids
            if len(ids)<96:continue
            prompt=ids[-96:]
            goal=tok.encode(q.group(0),add_special_tokens=False).ids
            if not goal or tok.encode(chunk+q.group(0),add_special_tokens=False).ids!=ids+goal:continue
            if tuple(prompt) in seen:continue
            seen.add(tuple(prompt))
            hit=any(prompt[j:j+len(goal)]==goal for j in range(len(prompt)))
            output.append(Last(book*100+len(chosen),prompt+goal,len(prompt),str(book),False,hit,q.group(1).istitle(),str(book)))
            chosen.append(start)
            if len(chosen)==target:break
        assert chosen
    return output
def variants(tok,base):
    @lru_cache(maxsize=None)
    def split(k):
        s=tok.decode([int(k)],skip_special_tokens=False)
        if not re.fullmatch(r' [a-zA-Z]{3,}',s):return
        for i in sorted(range(2,len(s)),key=lambda i:(abs(i-1-(len(s)-1)/2),i)):
            left=tok.encode(s[:i],add_special_tokens=False).ids
            right=tok.encode(s[i:],add_special_tokens=False).ids
            if len(left)==len(right)==1 and tok.decode(left+right,skip_special_tokens=False)==s:
                return left+right
    cases={key:[] for key in ['literal','disrupt','placebo']}
    records=[]
    def is_end(ids,i):
        if i+1==len(ids):return False
        return not tok.decode([ids[i+1]],skip_special_tokens=False)[:1].isalpha()
    for r in base:
        if r.length!=1:continue
        k=r.correct[0];pair=split(k);past=r.seq[:r.n]
        if not pair or past.count(k)!=1:continue
        ix=past.index(k)
        if not is_end(past,ix):continue
        text=tok.decode([k],skip_special_tokens=False)
        def distance(j):
            other=tok.decode([past[j]],skip_special_tokens=False)
            return (int(text[1].isupper()!=other[1].isupper()),abs(len(other)-len(text)),abs(ix-j),j)
        pool=[j for j in range(r.n-1) if j!=ix and split(past[j]) and is_end(past,j)]
        if not pool:continue
        control=min(pool,key=distance)
        def splice(where):
            return past[:where]+split(past[where])+past[where+1:]
        text0=tok.decode(past,skip_special_tokens=False)
        for key,prefix in [('literal',past),('disrupt',splice(ix)),('placebo',splice(control))]:
            assert tok.decode(prefix,skip_special_tokens=False)==text0
            assert len(prefix)==r.n+int(key!='literal')
            # The remaining two canonical tokens give exactly the same bytes via either k or pair.
            alt=prefix+pair
            assert tok.decode(alt,skip_special_tokens=False)==tok.decode(r.seq,skip_special_tokens=False)
            cases[key].append(Last(r.i,alt,len(prefix),r.group,False,key=='disrupt',r.starts,r.cluster))
        records.append(dict(index=r.i,gold=k,distance=r.n-ix,control_distance=r.n-control,case_diff=distance(control)[0],len_diff=distance(control)[1]))
    return cases,records
def contract(tok):
    raw=build(tok,'lambada');series,ctrl=variants(tok,raw)
    data={name:describe(values) for name,values in series.items()}
    data['checks']={'matched_case':sum(s['case_diff']==0 for s in ctrl),'matched_length':sum(s['len_diff']==0 for s in ctrl)}
    data['books']=describe(books(tok))
    data['lambval']=describe(build(tok,'lambval'))
    data['lambtest']=describe(build(tok,'lambtest'))
    return data
if __name__=='__main__':
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    evidence=contract(tok)
    print(evidence)
    p=Path('reports/native/wordpath')/'fixed.json'
    if p.exists():assert evidence==json.loads(p.read_text())
    else:p.write_text(json.dumps(evidence,indent=2))
