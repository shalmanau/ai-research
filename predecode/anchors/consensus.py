"""Cross-language alignment using disjoint monolingual similarity graphs."""
import sys,os,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dissent'))
from blind import *
import fetch
fetch.P=Path('dissent/data')
def get(split,l,n=512,ix=0):
    rows=read('massive',l,split)
    assert len(rows)>=n
    per=np.random.default_rng(8329).permutation(len(rows))[ix*n:(ix+1)*n]
    return np.array([rows[i]['id'] for i in per]),[rows[i]['text'] for i in per]
def shuffle(g,s):
    G,L=g
    return G[np.ix_(s,s)],L[s]
def assess(p,x,y):
    i,j=p.argmax(1),p.argmax(0)
    return 50*((x==y[i]).mean()+(y==x[j]).mean())
def normall(g):
    G,L=g
    u=center(G);u=np.sign(u)*np.abs(u)**.75
    return norm(u)
def compute(desc):
    a=desc[0];b=desc[1]
    return blind(a[0],b[0],a[1],b[1])
def project(g,p):
    G,L=g
    z=p.T@G@p
    return z,(p.T@L.astype('f'))
def makegraph(G,L,w):
    return sum(a*b for a,b in zip(G,w))/sum(w),sum(a*b for a,b in zip(L,w))/sum(w)
def pilot(n=512,split='validation',ix=0):
    ls=['en','de','es','fr','nl','pt','it','ru','zh-CN','ja','ar','ko','tr','pl']
    start=time.monotonic();gs={};keys={}
    for i,lang in enumerate(ls):
        ids,texts=get(split,lang,n=n,ix=ix)
        s=np.random.default_rng(12175+i*157).permutation(n)
        gs[lang]=features([texts[j] for j in s])
        keys[lang]=ids[s]
    G,L=[gs['en'][0]],[gaussian(gs['en'][1][:,None]).ravel()]
    w=[1.]
    lang0=ls[0]
    for i,lang in enumerate(ls[1:7]):
        z=gs[lang]
        p=compute((z,gs['en']))
        g,l=project((z[0],gaussian(z[1][:,None]).ravel()),p)
        c=np.corrcoef(g.ravel(),G[0].ravel())[0,1]
        print('anchor',lang,round(assess(p,keys[lang],keys[lang0]),2),round(c,4),round(time.monotonic()-start,1),flush=True)
        G.append(g);L.append(l);w.append(1.)
    composites=[gs['en'],makegraph(G,L,w),makegraph(G,L,[4]+[1]*6)]
    for lang in ls[7:]:
        z=gs[lang]
        scores=[]
        for ref in composites:
            p=compute((z,ref));scores.append(round(assess(p,keys[lang],keys[lang0]),2))
        print('hard',lang,scores,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':pilot()
