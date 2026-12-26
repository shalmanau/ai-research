"""Full-head measurements for every one of the original 24 illustrative prompts."""
import sys,json,hashlib,time,csv
from pathlib import Path
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C.parents[1]/'native'))
from knob_model import Llama,t,np,F,Edit,set_value,as_edit
from source import sha,get
K='model.layers.layers.0.mlp.'
def readplans():
    data=json.load(open('reports/native/edit/frozen.json'))
    cfg=[Edit('0.mlp.up_proj',3051,762,.49609375,.49609375),as_edit(data['az']),as_edit(data['feedback'])]
    cfg.append(Edit('0.mlp.up_proj',3051,762,.49609375,12.))
    return cfg
def visible(lex,k):
    return lex.decode([int(k)],skip_special_tokens=False)
def choices(tok):
    people='Max Jack Leo Tom Lucy Sam Anna Kate John Peter Mary Bob Jane Mike James Alex Lily David Oliver Alice Henry Molly Sarah Charlie Mark Chris Rose Ben'.split()
    pets=['dog','cat','friend','brother','sister','horse','teacher','son','daughter','bird','neighbor','father']
    en=lambda txt:tok.encode(txt,add_special_tokens=False).ids
    def admissible(labels):return [v for v in labels if len(en(' '+v))==1 and visible(tok,en(' '+v)[0])==' '+v]
    people=admissible(people);pets=admissible(pets)
    assert 'Max' in people and 'dog' in pets
    entries=[]
    for j,k in enumerate(pets):
        g=[]
        for i,p in enumerate(people):
            text=f'The name of my {k} is {p}. My {k} is called'
            ids=en(text);goal=en(' '+p)[0]
            assert en(text+' '+p)==ids+[goal]
            assert len(ids)<=20
            g.append(dict(ids=ids,goal=goal))
        entries.append(g)
    return dict(people=people,pets=pets,entries=entries)
def listf(x,r=7):return x.double().cpu().numpy().round(r).tolist()
def score(m,Y):
    logits=m.unembed(Y).float()
    lp=logits.log_softmax(-1)
    prob=lp.exp()
    ranks,idx=t.topk(logits,8,dim=-1)
    Q=prob.gather(1,idx)
    return idx,Q,ranks,logits
@t.inference_mode()
def run():
    t.set_num_threads(1)
    m=Llama()
    dest=Path('cache/weight');dest.mkdir(exist_ok=True,parents=True)
    spec=json.loads((C.parent/'original/spec.json').read_text())
    assert spec['sha']==sha(get('llama','model.safetensors'))
    original=json.loads((C.parent/'original/observations.json').read_text())['sentences']
    choices_data=choices(m.tok)
    n=len(original)
    assert n==24
    batch=t.zeros(n,max(len(r['ids']) for r in original),dtype=t.long)
    last=t.as_tensor([len(r['ids'])-1 for r in original])
    sample=[dict(text=r['prompt'],ids=r['ids'],rows=[]) for r in original]
    for i,r in enumerate(original):batch[i,:len(r['ids'])]=t.tensor(r['ids'])
    before=m.linear;settings=readplans();gloss={};stats=[]
    capture={}
    def watch(x,key):
        y=before(x,key)
        if key==K+'gate_proj':
            capture['gate'].append(y[:,:,3051].clone())
            capture['index'].append(x[:,:,762].clone())
        return y
    m.linear=watch
    started=time.monotonic()
    report=[]
    for it,op in enumerate(settings):
        capture={'gate':[],'index':[]}
        set_value(m,op)
        try:z,_=m.trajectory(batch,12)
        finally:set_value(m,op,True)
        X=t.stack(z)[:,:,0];theta=t.rad2deg(t.acos(F.cosine_similarity(X[:-1],X[1:],dim=-1).clamp(min=-1.,max=1.)))
        g=t.stack(capture['gate']);s=t.stack(capture['index'])
        assert g.shape==(12,*batch.shape)
        v=m.w[K+'down_proj.weight'][:,3051].norm()
        local=(F.silu(g)*s*op.delta).abs()*v
        for i,r in enumerate(sample):
            ix=int(last[i])
            r['rows'].append(dict(weight=op.after,norm=listf(X[:,i].norm(dim=-1),4),angle=listf(theta[:,i],5),
                 gate=listf(g[:,i,0],5),other=listf(g[:,i,1:ix+1].amax(-1),5),direct=listf(local[:,i,0]),
                 maxOther=listf(local[:,i,1:ix+1].amax(-1)),top={}))
        print('trace',it,float(op.after),round(time.monotonic()-started,1),flush=True)
        for k in range(6,13):
            y=m.exit(z[k][t.arange(n),last])
            idx,prob,rank,L=score(m,y)
            if k in (8,10):
                selected=[0,3,12,22]
                np.save(dest/f'full-{it}-{k}.npy',L[selected].numpy())
                np.save(dest/f'out-{it}-{k}.npy',y[selected].numpy())
            for i,r in enumerate(sample):
                a=[[int(q),round(float(p),8),round(float(h),6)] for q,p,h in zip(idx[i],prob[i],rank[i])]
                if it==0:
                    old=original[i]['scores'][str(k)]['tops']
                    assert all(q==u and abs(p-w)<.00006 for (q,p,h),(u,w) in zip(a,old))
                r['rows'][-1]['top'][str(k)]=a
                for q in r['ids']+[u[0] for u in a]:gloss[q]=visible(m.tok,q)
                report.append(dict(id=i,setting=it,weight=op.after,k=k,token=a[0][0],p=a[0][1]))
        print('complete',it,round(time.monotonic()-started,1),flush=True)
        (dest/'inprogress.json').write_text(json.dumps(sample,ensure_ascii=False))
    result=dict(lex=gloss,prompts=sample,combo=choices_data)
    (C/'recordings.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')))
    with (C/'prompts.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=report[0]);w.writeheader();w.writerows(report)
    for i,r in enumerate(sample):
        print(i,repr(r['text']),[repr(gloss[r['rows'][j]['top'][str(k)][0][0]]) for j,k in ((0,8),(1,8),(2,8),(0,10),(0,12),(3,12))])
if __name__=='__main__':run()
