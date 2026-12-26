"""Evaluate calibrated consensus over seven independently represented corpora."""
from consensus import *
def run(n,ix,split='test'):
    anchors=['en','de','es','fr','nl','pt','it']
    ls=anchors+['ru','zh-CN','ja','ar','ko','tr','pl','hi','he','id']
    gs={};keys={};start=time.monotonic()
    for i,lang in enumerate(ls):
        ids,texts=get(split,lang,n=n,ix=ix)
        s=np.random.default_rng(12175+i*157+ix*1147).permutation(n)
        gs[lang]=features([texts[j] for j in s])
        keys[lang]=ids[s]
    G,L=[gs['en'][0]],[gaussian(gs['en'][1][:,None]).ravel()]
    w=[4.]
    rows=[];stow={}
    def add(lang,method,p):
        i,j=p.argmax(1),p.argmax(0)
        a,b=keys[lang],keys['en']
        stow[lang+'-'+method]=np.stack([a==b[i],b==a[j]]).astype('int8')
        z=dict(n=n,cohort=ix,lang=lang,method=method,score=assess(p,a,b))
        rows.append(z)
    for i,lang in enumerate(ls[1:7]):
        z=gs[lang];p=compute((z,gs['en']));add(lang,'anchor',p)
        g,l=project((z[0],gaussian(z[1][:,None]).ravel()),p)
        G.append(g);L.append(l);w.append(1.)
    composites=[gs['en'],makegraph(G,L,w)]
    for lang in ls[7:]:
        z=gs[lang]
        for ref,method in zip(composites,['pair','consensus']):
            p=compute((z,ref));add(lang,method,p)
        print(ix,lang,[round(z['score'],2) for z in rows[-2:]],round(time.monotonic()-start,1),flush=True)
    np.savez_compressed('results/consensus'+str(ix)+'.npz',**stow)
    return rows
if __name__=='__main__':
    rows=[]
    for j in range(3):
        rows+=run(512,j)
        with open('results/consensus.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
