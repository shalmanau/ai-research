"""Independent article windows test the transfer of analytical column aliases."""
from impulse_equivalence import *
from impulse_eval import Full
import resource
def articles(m):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    tkr=Tokenizer.from_file(str(m.root/'tokenizer.json'))
    file=BASE/'cache/w2-train.parquet'
    source=json.loads((OUT/'muon/eval.json').read_text())['source']
    assert sha(file)==source['wiki'] and sha(m.root/'tokenizer.json')==source['tokenizer']
    excluded={z['article'] for z in source['articles']}
    pool=[];article=None
    for i,raw in enumerate(pq.read_table(file,columns=['text'],use_threads=False)['text'].to_pylist()):
        s=raw.strip()
        if not s:continue
        if s.startswith('=') and s.endswith('=') and s.count('=')==2:
            article=[i,[]];pool.append(article)
        if article:article[1].append(s+'\n')
    rng=np.random.default_rng(711734);wiki=[];meta=[]
    for a in rng.permutation(len(pool)-100)+100:
        if a in excluded:continue
        row,parts=pool[a]
        ids=[]
        for s in parts:ids.extend(tkr.encode(s,add_special_tokens=False).ids)
        if len(ids)<48:continue
        start=int(rng.integers(len(ids)-47))
        meta.append(dict(article=int(a),row=row,offset=start,tokens=len(ids)))
        wiki.append(ids[start:start+48])
        if len(wiki)==12:break
    assert len({q['article'] for q in meta})==12
    return np.asarray(wiki,dtype='int64'),meta

def measure(m,u,rows):
    y=m.norm(t.stack([z[:,4:-1] for z in rows.values()]).flatten(1,2),m.exit_w)
    gold=t.as_tensor(u[:,5:],dtype=t.long).flatten()
    names=list(rows)
    refs=[names.index(s) for s in ('teacher','auto','pilot')]
    stages=[];block=max(1,128//len(rows))
    for j in range(0,len(gold),block):
        p=F.linear(y[:,j:j+block].contiguous(),m.head).log_softmax(-1)
        idx=gold[None,j:j+block].expand(len(rows),-1)
        best=p.argmax(-1)
        kl=[]
        for r in refs:
            teacher=p[r:r+1]
            kl.append(((teacher-p)*teacher.exp()).sum(-1))
        nll=-p.gather(-1,idx[:,:,None]).squeeze(-1)
        z=t.stack((*kl,nll,(best==idx).float(),(best==best[:1]).float()),-1)
        stages.append(z.numpy())
        del p,teacher,z
    scores=np.concatenate(stages,axis=1).reshape(len(names),len(u),43,6)
    for i,r in enumerate(refs):assert (scores[r,:,:,i]==0).all()
    return scores

@t.inference_mode()
def run():
    verify_choices()
    tic=time.perf_counter();m=Full('muon')
    u,articles_meta=articles(m)
    anchors={};cases={}
    for tag in ANCHORS:
        e,trial=committed(tag)
        anchors[tag]=e
        for row in trial:
            if row['index']>=4 or row['method'] not in ('analytic','permuted'):continue
            cases[f"{tag}-{row['method']}-{row['index']}"]=op(row)
    assert len(cases)==16
    config=dict(articles=articles_meta,ids=hashlib.sha256(u.astype('<i8').tobytes()).hexdigest(),
                cases={k:asdict(v) for k,v in {**anchors,**cases}.items()},model=m.pin,
                fields=['kl_teacher','kl_auto','kl_pilot','nll','accuracy','agree'])
    dump(config,EQUIV/'articles.json')
    out=[]
    for j in range(0,len(u),4):
        inp=u[j:j+4];h=m.enter(inp)
        baseline=m.roll(h,m.L)
        rows={'teacher':baseline[m.L],'ordinary':baseline[m.k]}
        cache={}
        for name,e in {**anchors,**cases}.items():
            if e not in cache:cache[e]=m.roll(h,m.k,e)[-1]
            rows[name]=cache[e]
        obs=measure(m,inp,rows)
        out.append(obs)
        np.savez_compressed(EQUIV/'articles.npz',methods=list(rows),scores=np.concatenate(out,1))
        print(j+len(inp),round(time.perf_counter()-tic),round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
              np.round(obs.mean((1,2))[:,0],4),flush=True)
    config['elapsed']=time.perf_counter()-tic
    dump(config,EQUIV/'articles.json')
if __name__=='__main__':run()

