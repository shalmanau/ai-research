"""An offline Russian experiment. Real measurements, decoded from anonymous scores in the browser."""
from pathlib import Path
import numpy as np,json,hashlib,gzip,base64,csv,sys
from tokenizers import Tokenizer
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'native'))
from source import get
folder=Path(__file__).resolve().parent
def read():
    raw=(root/'data/binding/bindings.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d'
    data=json.loads(raw);rows=data['rows'];ids=data['names'][1]
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    def decode(q):return tok.decode(list(map(int,q)),skip_special_tokens=False)
    names=[decode([x]).strip() for x in ids]
    lookup={(r['frame'],r['role'],r['name'],r['query']):j for j,r in enumerate(rows) if r['kind']=='dual'}
    I=np.array([[lookup[f,k,i,q] for i in [p,p+14] for q in range(2)] for f in range(4) for k in range(12) for p in range(14)])
    assert I.shape==(672,4)
    T=[[decode(rows[j]['ids']) for j in g] for g in I]
    labels=np.array([r['goal'] for r in rows])[I]
    assert np.array_equal(labels,np.array([[ids[i%14],ids[i%14+14],ids[i%14+14],ids[i%14]] for i in range(len(T))]))
    with np.load(root/'data/binding/scored.npz') as z:
        Z=z['stats'][:,I]
        keys=list(map(str,z['methods']))
    best=Z[...,0].astype(int)
    tokens={int(v):decode([v]) for v in np.unique(best)}
    for g,i in enumerate(T):
        for j,r in enumerate(i):
            assert r.count(names[g%14])>=1 and r.count(names[g%14+14])>=1
    assert np.isfinite(Z).all()
    # Sparse table includes 28 raw logits and three quantities derived from the exact 128256-way readout.
    payload=np.concatenate((Z[...,[0,4,2]],Z[...,6:]),-1).astype('<f4')
    assert payload.shape==(24,672,4,31)
    packed=base64.b64encode(gzip.compress(payload.tobytes(),compresslevel=8,mtime=0)).decode()
    meta=dict(names=names,ids=ids,words=tokens,keys=keys,text=T,sha256=hashlib.sha256(payload.tobytes()).hexdigest())
    return meta,packed,payload
def expected(data,values):
    def ranks(z):
        d=(z[:,:,0]-z[:,:,1]-z[:,:,2]+z[:,:,3])*.25
        return d.argmax(-1),d.argmin(-1)
    z=values[...,3:].astype('d')
    people=np.arange(672)%14
    ans=np.stack((people,people+14,people+14,people),-1)
    targets=np.array(data['ids'])[ans]
    correct=values[:,:,:,0]==targets
    a,b=ranks(z)
    p=np.exp(z-z.max(axis=-1,keepdims=True));p/=p.sum(axis=-1,keepdims=True)
    c,d=ranks(p)
    full=correct.all(axis=-1)
    recovered=(a==people)&(b==people+14)
    prob=(c==people)&(d==people+14)
    result=[]
    for j,key in enumerate(data['keys']):
        each=correct[j].sum(1)
        ordinary=correct[j,:,:2].all(-1)
        narrow=(z[j].argmax(-1)==ans)[:,:2].all(-1)
        result.append(dict(key=key,direct=int(each.sum()),pairs=int(ordinary.sum()),pool=int(narrow.sum()),
                    quartet=int(full[j].sum()),raw=int(recovered[j].sum()),soft=int(prob[j].sum()),
                    hidden=int((recovered[j]&(each==0)).sum()),both=int((recovered[j]&prob[j]).sum())))
    with open(folder/'checks.csv','w') as f:w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
    j=data['keys'].index('raw@8')
    assert result[j]['raw']==587 and result[j]['direct']==133
    good=np.flatnonzero(recovered[j]&~prob[j]&(correct[j].sum(1)==0))
    print('initial ids',good[:8],result[j])
    print('model-wise',[(k['key'],k['raw'],k['soft'],k['hidden']) for k in result])
if __name__=='__main__':
    data,packed,payload=read();expected(data,payload)
    if 'check' in sys.argv:sys.exit(0)
    page=(folder/'index.src').read_text()
    for k,s in [('CSS',(folder/'page.css').read_text()),('JS',(folder/'work.js').read_text()),
                ('DATA',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')),('ZIP',packed)]:
        assert page.count('%%'+k+'%%')==1
        page=page.replace('%%'+k+'%%',s)
    target=folder.parent/'names.html';target.write_text(page)
    print(target.name,len(page.encode()),data['sha256'])
