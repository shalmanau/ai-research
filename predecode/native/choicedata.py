"""MIB IOI and CBT. Pinned public data, causal continuation vs finite cloze suffix."""
from texts import *
from dataclasses import dataclass
from collections import Counter
import re
MIB='e5f3468f3af4c0883be35cd3bced8c711c95d286'
CBT='72b5c46b1248e3316360f0f2f0b2c39e773b68e4'
SHA=dict(ioi_test='030354654ea1b0b0147eb07f427be0f1ac71beed63a784a76d1581f52e722ebc',
         ioi_dev='721d6e7a26962c9cc3008029c7327522cb72b9b03e1fa7a9c2da51ab86372c72',
         NE_test='670346965a8886436d9321d69aac10b36610a042a9d124390f88a258f5757af6',
         NE_validation='54ccd4a04d43a309ee6b0829ac737b7d7a70a0031827b58d31a4da080d07de97',
         CN_test='f9647bc0112b98b7206a60af78bc5551f9f07f21baa5768c233ee3f3f0bbe71a',
         CN_validation='94a85928850253a6a62769ceca5da06800340514f7c318e3204a98b7f3fa7599')
def items(name):
    kind,split=name.split('_')
    if kind=='ioi':
        p=download(f'https://huggingface.co/datasets/mib-bench/ioi/resolve/{MIB}/{split}.json',BASE/('ioi-'+split+'.json'))
    else:
        p=download(f'https://huggingface.co/datasets/cam-cst/cbt/resolve/{CBT}/{kind}/{split}-00000-of-00001.parquet',BASE/('cbt-'+name+'.parquet'))
    assert sha(p)==SHA[name]
    return json.loads(p.read_bytes()) if kind=='ioi' else pq.read_table(p).to_pylist()
@dataclass
class Entry:
    idx:int
    variant:int
    group:int
    inputs:list
    targets:list
    length:list
    answer:int
    freq:list
    last:list
    identity:str
    @property
    def cost(self):
        return len(self.inputs)+sum(len(q)-1 for q in self.targets)
def chars(txt):return hashlib.sha256(txt.encode()).hexdigest()[:20]
def case(toker,question,words,ans,i,variant,cluster,book='',after='',suf=0):
    enc=lambda s:toker.encode(s,add_special_tokens=False).ids
    src=enc(question)
    assert src and len(words)==len(set(words)) and 0<=ans<len(words)
    length=[];options=[];freq=[];last=[]
    trailer=enc(after)[:suf]
    for option in words:
        seq=enc(' '+option)
        assert seq
        # The full-sequence check certifies all prefix/answer/suffix boundaries in one tokenization.
        actual=enc(question+' '+option+(after if suf else ''))
        assert actual[:len(src)+len(seq)+len(trailer)]==src+seq+trailer,(i,variant,option,len(seq),len(src))
        length.append(len(seq));options.append(seq+trailer)
        pat=r'(?<!\w)'+re.escape(option)+r'(?!\w)'
        loc=[k.start() for k in re.finditer(pat,question)]
        freq.append(len(loc));last.append(max(loc,default=-1))
    return Entry(i,variant,cluster,src,options,length,ans,freq,last,chars(book or question))
def ioi(tok,split='test',count=None):
    records=items('ioi_'+split)
    groups=sorted(set(r['template'] for r in records))
    keys=['','s1_io_flip_counterfactual','s2_io_flip_counterfactual','s1_ioi_flip_s2_ioi_flip_counterfactual']
    z=[]
    for i,r in enumerate(records[:count]):
        for v,key in enumerate(keys):
            a=r[key] if key else r
            assert a['choices']==r['choices']
            assert a['answerKey']==(v//2)^r['answerKey']
            z.append(case(tok,a['prompt'],a['choices'],a['answerKey'],i,v,groups.index(r['template'])))
    return z
def cbt(tok,part,split='test',count=None,suffix=4):
    records=items(part+'_'+split)
    z=[];texts={}
    for i,r in enumerate(records[:count]):
        book=' '.join(r['sentences'])
        assert len(r['sentences'])==20
        options=r['options']
        # The field uses | as a separator. Four NE records include the same character as an option.
        if len(options)!=10:
            assert part=='NE' and split=='test' and i in (1002,1282,1596,2232)
            assert options[-2:]==['',''] and book.count('|')+r['question'].count('|')==1
            options=options[:-2]+['|']
        assert len(options)==10 and all(options)
        question=book+' '+r['question']
        before,after=question.split('XXXXX')
        assert before[-1]==' '
        z.append(case(tok,before[:-1],options,options.index(r['answer']),i,0,
                      texts.setdefault(book,len(texts)),book,after,suffix))
    return z
def profile(data):
    h=hashlib.sha256()
    for r in data:h.update(json.dumps(vars(r),sort_keys=True).encode())
    return dict(count=len(data),groups=len(set(e.group for e in data)),digest=h.hexdigest(),
                contexts=len(set(e.identity for e in data)),single=sum(e.length[e.answer]==1 for e in data),
                imbalance=sum(len(set(e.length))>1 for e in data),prefix_max=max(len(e.inputs) for e in data),
                length_max=max(len(e.inputs)+max(map(len,e.targets)) for e in data),
                prefix=sum(len(e.inputs) for e in data),all=sum(e.cost for e in data),
                answer_seen=sum(e.freq[e.answer]>0 for e in data))
if __name__=='__main__':
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    for name in ['ioi','NE','CN']:
        ex=ioi(tok) if name=='ioi' else cbt(tok,name)
        print(name,profile(ex),flush=True)
