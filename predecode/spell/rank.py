"""One common candidate set for all scoring methods. Offline comparison and diagnostics."""
from prior import *
from lexicon import counts
import csv,math,sys
# Perform lexical search only once, independent of all scorers.
def all_edits(s):
    # word, type (0=ins,1=del,2=sub,3=swap), local index, inserted code
    for i in range(len(s)+1):
        a,b=s[:i],s[i:]
        for j,c in enumerate(string.ascii_lowercase,1):yield a+c+b,0,i,j
        if not b:continue
        if len(s)>1:yield a+b[1:],1,i,0
        for j,c in enumerate(string.ascii_lowercase,1):
            if c!=b[0]:yield a+c+b[1:],2,i,j
        if len(b)>1 and b[0]!=b[1]:yield a+b[1]+b[0]+b[2:],3,i,0
def search(vocab,ext,limit=4000):
    @functools.lru_cache(maxsize=limit)
    def lookup(w):
        meta=list(all_edits(w))
        lex=np.log1p(np.asarray([vocab[z[0]] for z in meta],dtype='f'))
        sym=np.log1p(np.asarray([ext[z[0]] for z in meta],dtype='f'))
        k,i,j=np.asarray([z[1:] for z in meta],dtype='i').T
        # channel assumes uniform location and type, uniform inserted or substituted character
        bias=np.choose(k,np.array([0,-math.log(26),-math.log(25),0],'f'))
        u=np.minimum(2,(k+1)//2)
        return tuple(z[0] for z in meta),u,i,j,k,bias,lex-math.log1p(vocab[w]),sym-math.log1p(ext[w])
    return lookup
def flatten(s,m):
    x,y,v=m
    assert x.shape==(len(s)+1,28)
    return np.concatenate([x.ravel(),y.ravel(),v.ravel()])
def info(row,lookup,clean=False):
    s=row.source if not clean else row.reference
    n=len(s)
    words=s.split()
    offsets=[];patterns=[];pos=0;good=None;chosen=None;p=0
    for r,w in enumerate(words):
        # If no sentence-level label, the only evaluated location is the annotated word.
        if r==row.index or row.full:
            names,u,i,j,k,bias,lex,sym=lookup(w)
            m=len(k)
            # Scores flattened [insert, replace/delete, swap].
            idx=np.where(u==2,(n*2+1)*28+pos+i,((n+1)*u+pos+i)*28+j)
            offsets.append(idx)
            patterns.append((k,bias,lex,sym,np.full(m,r,'i')))
            if r==row.index:
                chosen=slice(p,p+m)
                good=np.asarray([a+p for a,b in enumerate(names) if b==row.after])
                assert len(good) or clean
            p+=m
        pos+=len(w)+1
    k,bias,lex,sym,which=[np.concatenate(z) for z in zip(*patterns)]
    return np.concatenate(offsets),k,bias,lex,sym,which,chosen,good
def views(vals,k,b,lex,sym):
    # The joint controls always compare exactly the same set of candidates.
    u=vals['ppm6'];v=vals['ppm6r'];P=.5*(u+v);J=vals['joins4']
    X=.5*lex+.15*sym
    variants=dict(frequency=lex,external=sym,lex=X,ppm_left=u,ppm_right=v,ppm=P,joins=J,
                joins_prior=J+b,ppm_prior=P+b,lex_prior=X+.5*b,joins_lex=J+X*2+b,
                ppm_lex=P+2*X+b,both=.5*(P+J)+2*X+b,joins_lex_train=J+1.5*lex+b,
                ppm_lex_train=P+1.5*lex+b,combo_train=.5*(P+J)+1.5*lex+b)
    return variants
def evaluate(ds,lookup,vocab,methods=('ppm6','ppm6r','joins4'),limit=None,clean=False):
    records=cases(ds);start=time.monotonic()
    arrays={name:read(name,ds,clean) for name in methods}
    scores=collections.defaultdict(list)
    kinds=['ins','del','sub','swap'];stats=[];n=0
    for ri,row in enumerate(records[:limit]):
        src=row.reference if clean else row.source
        idx,k,b,lex,sym,word,select,ok=info(row,lookup,clean)
        n+=len(idx)
        vals={name:flatten(src,m[ri])[idx] for name,m in arrays.items()}
        candidates=views(vals,k,b,lex,sym)
        type_index=kinds.index(row.kind)
        stats.append([type_index,int(row.full),vocab[row.before],vocab[row.after],len(row.before),len(row.source)])
        if not clean:assert np.all(k[ok]==type_index)
        for name,value in candidates.items():
            kw=int(np.argmax(value[select])+select.start)
            ks=int(np.argmax(value))
            if not clean:
                best=float(np.max(value[ok]))
                rank=(value[select]>best)
                possible=int((rank & (k[select]==type_index)).sum()==0)
                data=[kw in ok,ks in ok,word[ks]==row.index,k[kw],k[ks],value[kw],value[ks],best,rank.sum()+1,possible]
            else:data=[0,0,word[ks]==row.index,k[kw],k[ks],value[kw],value[ks],0,0,0]
            scores[name].append(data)
        if ri%1000==999:print(ds,ri+1,n,round(time.monotonic()-start,1),flush=True)
    stats=np.asarray(stats)
    return stats,{k:np.asarray(v,dtype='f') for k,v in scores.items()}
def tabulate(ds,stats,arrays):
    k,full,before,after,_,_=stats.T
    results=[]
    for name,val in arrays.items():
        sub=val[full>0]
        def pc(v):return round(float(np.mean(v))*100,3) if len(v) else ''
        row=dict(dataset=ds,method=name,N=len(val),Nsent=len(sub),word=pc(val[:,0]),sentence=pc(sub[:,1]),
                 position=pc(sub[:,2]),imputed_type_ceiling=pc(val[:,9]),
                 Nwrongseen=int((before>0).sum()),wrongseen=pc(val[before>0,0]),Ntargetoov=int((after==0).sum()),targetoov=pc(val[after==0,0]),
                 ins=pc(val[k==0,0]),delete=pc(val[k==1,0]),sub=pc(val[k==2,0]),swap=pc(val[k==3,0]))
        results.append(row)
        print(ds,name,row['word'],row['sentence'],row['position'],row['targetoov'],row['wrongseen'],flush=True)
    return results
def run(sets,tag,clean=False,limit=None):
    vocab=counts();ext=counts('external');lookup=search(vocab,ext)
    rows=[]
    for ds in sets:
        stats,arrays=evaluate(ds,lookup,vocab,limit=limit,clean=clean)
        rows+=tabulate(ds,stats,arrays)
        # No raw strings stored, per-row correctness and scores.
        np.savez_compressed('reports/'+tag+'-'+ds+'.npz',stats=stats,**arrays)
        with open('results/'+tag+'.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run(sys.argv[1].split(','),sys.argv[2],*map(int,sys.argv[3:]))
