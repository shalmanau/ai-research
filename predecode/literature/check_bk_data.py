"""MIB IOI and CBT input checks, overlap audit and a causal cache model."""
import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
import re,sys,json,math,hashlib,csv
from tokenizers import Tokenizer
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'cache/native'
SHA={'ioi-test.json':'030354654ea1b0b0147eb07f427be0f1ac71beed63a784a76d1581f52e722ebc',
     'ioi-dev.json':'721d6e7a26962c9cc3008029c7327522cb72b9b03e1fa7a9c2da51ab86372c72',
     'cbt-NE_test.parquet':'670346965a8886436d9321d69aac10b36610a042a9d124390f88a258f5757af6',
     'cbt-NE_validation.parquet':'54ccd4a04d43a309ee6b0829ac737b7d7a70a0031827b58d31a4da080d07de97',
     'cbt-CN_test.parquet':'f9647bc0112b98b7206a60af78bc5551f9f07f21baa5768c233ee3f3f0bbe71a',
     'cbt-CN_validation.parquet':'94a85928850253a6a62769ceca5da06800340514f7c318e3204a98b7f3fa7599'}
VARIANTS=('', 's1_io_flip_counterfactual', 's2_io_flip_counterfactual', 's1_ioi_flip_s2_ioi_flip_counterfactual')


def load(name):
    file=BASE/name
    assert hashlib.sha256(file.read_bytes()).hexdigest()==SHA[name]
    return (json.loads(file.read_bytes()) if file.suffix=='.json' else
            pq.read_table(file,use_threads=False).to_pylist())


def save(name,items):
    with (HERE/f"bl-data-{name}.csv").open("w",encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=items[0]);out.writeheader();out.writerows(items)


def find(a,s):
    return [m.start() for m in re.finditer(r'(?<!\w)'+re.escape(a)+r'(?!\w)',s)]


def ioi():
    saved=[];context=[];allsets=[]
    for name in ('dev','test'):
        records=load(f'ioi-{name}.json')
        labels=Counter();templates=Counter();actors=set();contexts=set();pairs=set()
        c=Counter()
        for row in records:
            templates[row['template']]+=1
            base=row['choices']
            assert len(base)==len(set(base))==2
            actors.update(base);pairs.add(tuple(sorted(base)))
            for j,label in enumerate(VARIANTS):
                alt=row[label] if label else row
                a=alt['choices'];y=alt['answerKey'];x=alt['prompt']
                assert a==base
                labels[j,y]+=1
                loc=[find(k,x) for k in a]
                count=[len(q) for q in loc]
                c['count_below']+=count[y]<count[1-y]
                c['first_mentioned']+=loc[y][0]<loc[1-y][0]
                c['last_mentioned']+=loc[y][-1]>loc[1-y][-1]
                c['option0']+=y==0
                assert (count[y],count[1-y])==(1,2)
                contexts.add(x)
        item=dict(set=name,records=len(records),texts=4*len(records),unique=len(contexts),
                  templates=len(templates),names=len(actors),pairs=len(pairs),**dict(c),
                  **{f'variant{j}_zero':labels[j,0] for j in range(4)})
        print("IOI",item,flush=True)
        saved.append(item);allsets.append([contexts,actors,pairs,set(templates)])
    save('ioi',saved)
    overlap=[]
    for j,key in enumerate(('text','actor','unordered_pair','template')):
        a,b=[f[j] for f in allsets]
        overlap.append(dict(field=key,dev=len(a),test=len(b),intersection=len(a&b)))
    print('IOI overlap',overlap,flush=True)
    save('ioi-overlap',overlap)


def cache(x,vocab):
    counts=Counter(x)
    table=defaultdict(Counter)
    loc=defaultdict(list)
    for i,token in enumerate(x):
        loc[token].append(i)
        for k in range(1,min(5,i)+1):
            table[x[i-k:i]][token]+=1
    total={k:sum(f.values()) for k,f in table.items()}
    def loss(a,gold):
        h=x[-5:];n=len(a);s=0.;ans=None
        for i,v in enumerate(a+gold):
            p=(counts[v]+1/vocab)/(len(x)+1)
            for k in range(1,min(len(h),5)+1):
                key=h[-k:]
                if key in table:p=(table[key][v]+p)/(total[key]+1)
            assert 0.<p<1.
            s-=math.log(p);h=h[-4:]+(v,)
            if i+1==n:ans=s
        left=0;both=0
        for pos in loc[a[0]]:
            if x[pos:pos+n]!=a:continue
            l=r=0
            while l<5 and l<pos and x[pos-l-1]==x[-1-l]:l+=1
            while r<len(gold) and pos+n+r<len(x) and x[pos+n+r]==gold[r]:r+=1
            left+=2**l;both+=2**(l+r)
        return ans,ans/n,s,-left,-both
    return loss


def cloze(part,tokenizer):
    words=lambda s:tuple(tokenizer.encode(s,add_special_tokens=False).ids)
    vocab=tokenizer.get_vocab_size()
    print('tokenizer',vocab,flush=True)
    scores=[];answers=[];sizes=[];groups=set();docs=set();seen=[];overlaps=Counter()
    def book(row):return ' '.join(row['sentences'])
    dev=load(f'cbt-{part}_validation.parquet')
    bg={book(r) for r in dev}
    pg={(book(r),r["question"]) for r in dev}
    sg={s for r in dev for s in r["sentences"] if len(s.strip())>=40}
    test=load(f"cbt-{part}_test.parquet")
    assert len(test)==2500
    repaired=[]
    for i,row in enumerate(test):
        old=book(row);mask=row["question"]
        assert len(row['sentences'])==20
        groups.add(old);docs.add((old,mask))
        overlaps['story']+=old in bg
        overlaps['story_and_question']+=(old,mask) in pg
        overlaps['shared_sentence_40']+=any(s in sg for s in row['sentences'])
        prefix,tail=(old+' '+mask).split('XXXXX')
        assert prefix[-1]==' '
        prefix=prefix[:-1]
        opts=row['options']
        if len(opts)==11:
            assert part=='NE' and opts[-2:]==['',''] and (old+mask).count('|')==1
            opts=opts[:-2]+['|'];repaired.append(i)
        assert len(opts)==len(set(opts))==10 and all(opts)
        y=opts.index(row['answer'])
        q=words(prefix);right=words(tail)[:4]
        options=[words(' '+w) for w in opts]
        # Verify exact agreement with every output and trailer boundary.
        for w,a in zip(opts,options):
            full=words(prefix+' '+w+tail)
            assert full[:len(q)+len(a)+len(right)]==q+a+right
        pos=[find(w,prefix) for w in opts]
        freq=[len(p) for p in pos];last=[max(p,default=-1) for p in pos]
        seen.append(freq[y]>0)
        model=cache(q,vocab)
        rows=[model(a,right)+(-f,-j,-f-j/(len(prefix)+1),len(a),k)
              for k,(a,f,j) in enumerate(zip(options,freq,last))]
        scores.append(rows);answers.append(y);sizes.append(len(options[y]))
        if i%500==499:print(part,'processed',i+1,flush=True)
    names=('ngram','ngram_length','ngram_suffix4','copy_left','copy_suffix4','frequency','latest','freq_last','shortest','option0')
    h=np.array(scores)
    assert h.shape==(len(test),10,len(names)) and np.isfinite(h).all()
    if part=='NE':assert repaired==[1002,1282,1596,2232]
    stats=dict(part=part,n=len(test),stories=len(groups),story_question=len(docs),repaired=len(repaired),
               test_single=int((np.array(sizes)==1).sum()),target_seen=sum(seen),**dict(overlaps))
    print("CBT checks",stats,flush=True)
    proc=[]
    y=np.array(answers);sz=np.array(sizes)
    for group,mask in [('all',sz>0),('single',sz==1),('multi',sz>1),('signedoff',~np.isin(np.arange(len(y)),repaired))]:
        for j,key in enumerate(names):
            v=h[mask,:,j];ans=y[mask]
            wins=v==v.min(1,keepdims=True)
            correct=wins[np.arange(len(ans)),ans]
            row=dict(part=part,group=group,method=key,n=len(ans),accuracy=(v.argmin(1)==ans).mean(),
                     strict=np.mean(correct&(wins.sum(1)==1)),random_tie=np.mean(correct/wins.sum(1)),
                     tie=np.mean(wins.sum(1)>1))
            proc.append(row)
            if group=='all':print(part,key,round(float(row['accuracy']),5),round(float(row['random_tie']),5),flush=True)
    return stats,proc


if __name__=="__main__":
    ioi()
    tok=Tokenizer.from_file(str(BASE/"LoopLM-Llama3Arch-2x10-Muon/tokenizer.json"))
    stats=[];data=[]
    for part in ('NE','CN'):
        row,out=cloze(part,tok)
        stats.append(row);data.extend(out)
    save('cbt',stats);save('controls',data)
