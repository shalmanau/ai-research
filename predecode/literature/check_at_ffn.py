"""Local FFN response in AT. CPU, pure NumPy. See at-ffn-design.md."""
from check_at import field, setup, M, B, OUT, weights, unit, json, np, csv, sha256

def mlp():
    with (M/'model.safetensors').open('rb') as f:
        n=int.from_bytes(f.read(8),'little');h=json.loads(f.read(n))
        def get(name):
            rec=h['model.layers.layers.0.'+name+'.weight']
            assert rec['dtype']=='BF16'
            a,b=rec['data_offsets'];f.seek(8+n+a)
            payload=f.read(b-a)
            print(name,sha256(payload).hexdigest(),flush=True)
            return (np.frombuffer(payload,dtype='<u2').astype('uint32')<<16).view('float32').astype('d').reshape(rec['shape'])
        return [get('post_attention_layernorm')]+[get('mlp.'+key+'_proj') for key in ('gate','up','down')]

def ff(x,G,eps):
    y=x/np.sqrt((x*x).mean(-1,keepdims=True)+eps)*G[0]
    h=y@G[1].T
    h *= 1./(1.+np.exp(-h))
    h *= y@G[2].T
    return x+h@G[3].T,h

def sq(a):return float(a.ravel()@a.ravel())
def dot(a,b):return float(a.ravel()@b.ravel())
def stats(src,x,y,D,G,eps,order):
    z,a=ff(x,G,eps)
    z1,b=ff(x+D,G,eps)
    future,_=ff(y,G,eps)
    delta=b-a
    R=z1-z
    dF=R-D
    F2=sq(dF)
    W=G[3]
    assert np.sqrt(sq(delta@W.T-dF)/F2)<1.e-10
    score=(delta*(R@W)).sum(0)/sq(R)
    res=float(R.sum(0)@D)/sq(R)
    assert abs(res+score.sum()-1.)<2.e-10
    if order is None:
        assert src=='noise'
        order=np.argsort(-score,kind='stable')
        print('noise top 16',order[:16].tolist(),flush=True)
    tag=dict(src=src,rms_gain=np.linalg.norm(R)/(np.linalg.norm(D)*np.sqrt(len(R))),
           rms_ffn=np.linalg.norm(dF)/(np.linalg.norm(D)*np.sqrt(len(R))),
           explained_at_input=1-sq(x+D-y)/sq(x-y),explained=1-sq(z1-future)/sq(z-future),
           explained_unit=1-sq(unit(z1)-unit(future))/sq(unit(z)-unit(future)),
           res_share=res,best_local=int(score.argmax()),best_share=float(score.max()))
    rows=[]
    for n in (0,1,4,16,64,5376):
        idx=order[:n]
        val=delta[:,idx]@W[:,idx].T
        err=sq(R-D-val)
        proj=score[idx].sum()
        assert abs(proj-dot(val,R)/sq(R))<1.e-9
        r=dict(**tag,n=n,share=proj,top_with_D=1-err/sq(R),top_ffn=1-err/F2)
        rows.append(r)
        if n==4:print(r,flush=True)
    return rows,order
def main():
    W=weights();O,d,C=setup();G=mlp()
    cfg=json.loads((M/'config.json').read_text())
    rows=[];order=None
    for src in ('noise','validation','train'):
        a=np.load(B/f'path-llama-{src}-2-128-10-0.npy',mmap_mode='r')
        assert a.shape==(12,2,128,1536)
        z=np.stack([field(a[j-1,k],W,cfg,O)[4:127] for j in range(4,9) for k in range(2)])
        x=z[:6].reshape(-1,1536);y=z[4:].reshape(-1,1536)
        assert x.shape==y.shape==(738,1536)
        c,order=stats(src,x,y,3*d,G,cfg['rms_norm_eps'],order)
        rows+=c
    with (OUT/'at-ffn.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
