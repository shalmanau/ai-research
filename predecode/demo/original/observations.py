"""Unfiltered hand-authored short prompts. For illustration, never a quality benchmark."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'native'))
from dose import *
import json,math
from freeze import stamp
PROMPTS=[
 'The capital of France is',
 'The capital of Japan is',
 'The chemical symbol for oxygen is',
 'The largest planet in our solar system is',
 'The opposite of hot is',
 'Once upon a time, there was a little girl named',
 'The author of the novel Pride and Prejudice was',
 'Paris is to France as Rome is to',
 'A triangle is a polygon with three',
 'The colors of the flag are red, white, and',
 'In winter, the water in the lake turns into',
 'A red apple and a green pear. The pear is',
 'The name of my dog is Max. My dog is called',
 'The city of Berlin is the capital of',
 'He opened the door and saw a',
 'She put the letter in an envelope and',
 'def square(x):\n    return x',
 'for i in range(10):\n    print(',
 'Monday, Tuesday, Wednesday,',
 'one two three four five',
 'Water freezes at zero degrees',
 'The Earth orbits the',
 'Столица Франции —',
 'В начале было',
]
def trajectory(m,Q,last,q):
    # Right padding does not enter any score. Measurements are exclusively on unpadded query positions.
    z,_=m.trajectory(Q,12)
    take=lambda h:m.exit(h[t.arange(len(h),device=m.dev),last])
    hist={str(k):take(z[k]) for k in range(6,13)}
    r=t.cat([h[:,:1] for h in z],1)
    d=expand(m,q)
    tick=[6,7,8,9,10,11,12]
    cases=[(str(num),'standard',num*d) for num in (3,-3)]
    for name,k,x in sweep(m,z,cases,tick,cap=len(Q)):
        hist['beta'+name+'@'+str(k)]=take(x)
    for k in (7,8,9):
        x=t.cat([z[10-k][:,:1],z[0][:,1:]],1)
        for j in range(k):x=m.step(x,None,j)
        hist['lead@'+str(k)]=take(x)
    for j in (1,3):
        wait=stamp(m,r,12,'freeze',j)
        x=z[j]
        for it in range(j,12):
            x=m.step(t.cat([wait[:,it:it+1],x[:,1:]],1),None,it)
        hist['wait'+str(j)]=take(x)
    return hist,r
def rank(m,v):
    l=m.unembed(v).float()
    lp=l.log_softmax(-1)
    x,idx=t.topk(lp,6,-1)
    entropy=-(lp*lp.exp()).sum(1)
    return [dict(tops=[[int(i),round(math.exp(float(z)),8)] for i,z in zip(I,X)],entropy=round(float(e),6))
        for I,X,e in zip(idx,x,entropy)],l
@t.inference_mode()
def run():
    t.set_num_threads(1)
    m=model('llama','cpu')
    q=make_packet('reports/native')
    words=[m.tok.encode(p,add_special_tokens=False).ids for p in PROMPTS]
    n=len(words);N=max(map(len,words));seq=t.zeros((n,N),dtype=t.long)
    for i,w in enumerate(words):seq[i,:len(w)]=t.tensor(w)
    last=t.as_tensor([len(v)-1 for v in words])
    print(n,N,len(seq.flatten()),'begin',time.strftime('%T'),flush=True)
    data,r=trajectory(m,seq,last,q)
    directions=t.rad2deg(t.acos(F.cosine_similarity(r[:,:-1],r[:,1:],-1).clip(-1,1)))
    output=[];gloss={}
    checkdir=Path('cache/original');checkdir.mkdir(parents=True,exist_ok=True)
    for i,prompt in enumerate(PROMPTS):
        output.append(dict(prompt=prompt,ids=words[i],length=np.round(r[i].norm(dim=-1).numpy().astype('d'),2).tolist(),
                       bend=np.round(directions[i].numpy().astype('d'),4).tolist(),scores={}))
        for k in words[i]:gloss[k]=m.tok.decode([k],skip_special_tokens=False)
    for key,v in data.items():
        table,l=rank(m,v)
        for i,b in enumerate(table):
            output[i]['scores'][key]=b
            for k,prob in b['tops']:gloss[k]=m.tok.decode([k],skip_special_tokens=False)
        if key in ['8','10','12','beta3@8','beta-3@12','lead@8','wait1']:
            ids=[0,12,22]
            l[ids].contiguous().numpy().astype('<f4').tofile(checkdir/(key+'.bin'))
            v[ids].contiguous().numpy().astype('<f4').tofile(checkdir/(key+'.hidden'))
        print(key,time.strftime('%T'),flush=True)
    obj=dict(sentences=output,gloss=gloss)
    path=Path('demo/original/observations.json')
    path.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))
    for row in output:
        print(row['prompt'].replace('\n',' / '),*[repr(gloss[row['scores'][a]['tops'][0][0]]) for a in ('10','8','beta3@8','lead@8')])
if __name__=='__main__':run()
