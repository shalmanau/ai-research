from cases import *
from joins import *
from lexicon import counts
import csv,math
from functools import lru_cache
t.set_num_threads(1)
LETTERS=string.ascii_lowercase
def loadmodel(fn):
    ck=t.load(fn,weights_only=True,map_location='cpu')
    model=JoinNet(**ck['cfg'])
    model.load_state_dict(ck['state']);return model.eval()
@t.inference_mode()
def scores(model,texts,budget=4096):
    # No per-position input masks. One shared scan of the padded strings.
    r=model.R
    out=[None]*len(texts)
    order=np.argsort(list(map(len,texts)))
    k=0
    while k<len(order):
        take=1
        while k+take<len(order) and (take+1)*(len(texts[order[k+take]])+2*r)<=budget:take+=1
        sub=order[k:k+take]
        n=max(2,len(texts[sub[-1]]))
        x=t.full((len(sub),n+2*r),27,dtype=t.long)
        for i,j in enumerate(sub):
            x[i,r:r+len(texts[j])]=t.from_numpy(alphabet(texts[j]))
        arr=[z.cpu().numpy() for z in model.odds(x)]
        for i,j in enumerate(sub):
            out[j]=tuple(a[i,:len(texts[j])+1-u].copy() for u,a in enumerate(arr))
        k+=take
    return out
def one_edit(s):
    # Candidate index q=0 insert, 1 replace/delete, 2 transpose.
    for i in range(len(s)+1):
        a,b=s[:i],s[i:]
        for j,c in enumerate(LETTERS,1):yield a+c+b,0,i,j
        if not b:continue
        if len(s)>1:yield a+b[1:],1,i,0
        for j,c in enumerate(LETTERS,1):
            if c!=b[0]:yield a+c+b[1:],1,i,j
        if len(b)>1 and b[0]!=b[1]:yield a+b[1]+b[0]+b[2:],2,i,0
def tables(vocab,external,maxwords=10000):
    @lru_cache(maxsize=maxwords)
    def lookup(w):
        meta=list(one_edit(w))
        a=np.array([vocab[s] for s,*_ in meta]);b=np.array([external[s] for s,*_ in meta])
        # Each normalized log count is the log density difference for a unigram model.
        v=np.log1p(a)-math.log1p(vocab[w])
        e=np.log1p(b)-math.log1p(external[w])
        return ([z[0] for z in meta],np.array([z[1:] for z in meta],dtype='i').T,v,e)
    return lookup
def candidates(tables,word,i,odds):
    words,idx,bag,ext=tables(word)
    q,j,h=idx
    if odds is None:return words,idx,bag,ext,None
    x=j+i;a,b,c=odds
    vals=np.empty(len(q),'f')
    for axis,mat in enumerate((a,b,c)):
        sel=q==axis
        vals[sel]=mat[x[sel],h[sel]] if axis!=2 else mat[x[sel]]
    return words,idx,bag,ext,vals
def runs(text,scores_,lookup):
    for num,m in enumerate(re.finditer('[a-z]+',text)):
        w=m.group(0)
        yield num,m.start(),candidates(lookup,w,m.start(),scores_)
def predict_case(row,force,odds,lookup):
    best={}
    for pos,i,(words,idx,lex,ext,neural) in runs(row.source,odds,lookup):
        if force and pos!=row.index:continue
        mtx={'frequency':lex,'symfreq':ext}
        if neural is not None:
            mtx.update(dict(joins=neural,hybrid=neural+.60*lex,both=neural+.35*lex+.25*ext))
        for mode,values in mtx.items():
            k=int(np.argmax(values))
            if mode not in best or values[k]>best[mode][0]:best[mode]=(float(values[k]),pos,words[k],int(idx[0,k]))
    return best
def evalset(model,ds,lookup,empty=False,noise=False,fast=False):
    items=cases(ds)
    # Word list sources have no additional context.
    texts=[r.source for r in items]
    preds=scores(model,texts)
    metrics=collections.defaultdict(list); predictions=collections.defaultdict(list)
    for i,row in enumerate(items):
        for force in ([True,False] if row.full else [True]):
            for method,(v,j,z,u) in predict_case(row,force,preds[i],lookup).items():
                key=('word' if force else 'sentence',method)
                metrics[key].append((int(j==row.index and z==row.after),int(j==row.index),v))
                predictions[key].append((row.uid,j,z,v,row.kind))
    return metrics,predictions
def single(fn,sets,output):
    vocab=counts();external=counts('external')
    lookup=tables(vocab,external)
    net=loadmodel(fn)
    report=[];allpred={}
    for split in sets:
        start=time.monotonic()
        metrics,ps=evalset(net,split,lookup)
        for (task,method),rows in metrics.items():
            n=len(rows);acc=np.mean(rows,0)
            report.append(dict(source=split,task=task,n=n,method=method,correct=sum(x[0] for x in rows),exact=round(100*acc[0],3),location=round(100*acc[1],3)))
            allpred[split+'_'+task+'_'+method]=ps[task,method]
        print(split,len(cases(split)),round(time.monotonic()-start,1),{task+'-'+method:round(np.mean(rows,0)[0]*100,1) for (task,method),rows in metrics.items()},flush=True)
    with open(output+'.csv','w') as f:
        csvw=csv.DictWriter(f,fieldnames=list(report[0]));csvw.writeheader();csvw.writerows(report)
    with gzip.open('cache/spell/'+Path(output).name+'-preds.json.gz','wt') as f:json.dump(allpred,f)
if __name__=='__main__':
    import sys
    single(sys.argv[1],sys.argv[2].split(','),sys.argv[3])
