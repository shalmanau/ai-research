"""Token-level continuation tasks; no model-specific template and no prompt tuning."""
from external import *
from dataclasses import dataclass
import re,csv,hashlib
def clean(s):
    s=s.strip().replace(' [title]','. ')
    return re.sub(r'\[.*?\]','',s).replace('  ',' ')
def pairs(key,row):
    if key=='lambada':
        p,a=row['text'].rsplit(' ',1)
        return p,[' '+a],0
    if key=='hella':
        context=row['ctx_a']+' '+row['ctx_b'].capitalize()
        p=clean(row['activity_label']+': '+context)
        ans=[' '+clean(e) for e in row['endings']]
        return p,ans,int(row['label'])
    if key in ['easy','arc']:
        p='Question: '+row['question']+'\nAnswer:'
        label=row['choices']['label'].index(row['answerKey'])
        return p,[' '+s for s in row['choices']['text']],label
    if key=='human':
        return row['prompt'],[row['canonical_solution']],0
    if key=='mbpp':
        return '"""'+row['text']+'"""\n',[row['code']],0
    raise KeyError(key)
@dataclass
class Entry:
    sample:int
    cluster:str
    choice:int
    label:int
    sequence:list
    prefix:int
    chars:int
    cut:int
    @property
    def goal(self):return self.choice==self.label
    @property
    def size(self):return len(self.sequence)-self.prefix

def examples(tok,key,n=None,maxlen=1024,offset=0):
    data=list(rows(key))
    order=np.arange(len(data))
    if key=='hella':order=np.random.default_rng(897).permutation(order)
    selected=order[offset:offset+n] if n is not None else order[offset:]
    fh=hashlib.sha256()
    out=[];ambiguous=0
    for i in selected:
        row=data[i];p,answers,label=pairs(key,row)
        assert 0<=label<len(answers)
        group=hashlib.sha256(str(row.get('source_id',i)).encode()).hexdigest()[:16]
        for j,s in enumerate(answers):
            q=p.rstrip()
            v=p[len(q):]+s
            en=lambda txt:tok.encode(txt,add_special_tokens=False).ids
            P=en(q);C=en(v)
            full=en(q+v)
            if P+C!=full:ambiguous+=1
            # Explicit prefix boundary. Tokenize the continuation independently in every model.
            assert len(P) and len(C)>0
            cut=max(0,len(P)+len(C)-maxlen)
            if cut>=len(P):
                # If an entire program exceeds context, retain a prefix and truncate the end of code.
                assert key in ('mbpp','human')
                keep=min(len(P),maxlen//4)
                C=C[:maxlen-keep];P=P[-keep:]
            elif cut:P=P[cut:]
            ids=P+C
            assert len(ids)<=maxlen and len(P)>0
            fh.update(np.array([int(i),j,label,len(P),len(C)]+ids,'<i4').tobytes())
            out.append(Entry(int(i),group,j,label,ids,len(P),max(1,len(s.strip())),cut))
    print(key,'examples',len(selected),'alternatives',len(out),'total tokens',sum(len(r.sequence) for r in out),
          'scored tokens',sum(r.size for r in out),'max length',max(map(lambda r:len(r.sequence),out)),
          'truncated',sum(bool(r.cut) for r in out),'boundary disagreements',ambiguous,'digest',fh.hexdigest(),flush=True)
    return out

def chunks(items,budget=2048):
    group=[]
    for item in sorted(items,key=lambda q:len(q.sequence)):
        if group and ((1+len(group))*len(item.sequence)>budget or len(group)>=128):
            yield group;group=[]
        group.append(item)
    if group:yield group
if __name__=='__main__':
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    for key in DATASETS:examples(tok,key)
