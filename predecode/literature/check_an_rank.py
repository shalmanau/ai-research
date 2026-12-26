"""AN. Exact interpolation by unrestricted extra KV slots, on fixed finite queries. See an-rank-design.md."""
from check_an import B, M, OUT, np, csv, json, sq, projections, weights, logits, rotary, att
from hashlib import sha256


def svd_data(A):
    u,s,v=np.linalg.svd(A,full_matrices=True)
    return s,v[len(A):,:].T


def ranks(A,Q,Y,L):
    m,d=A.shape
    assert Y.shape==Q.shape==(m,d) and L.shape==(m,1) and m<=d//2
    ln=lambda a:np.linalg.norm(a)
    Avals,E=svd_data(A)
    s=np.linalg.svd(Y@E,compute_uv=False)
    q=np.linalg.svd(Q,compute_uv=False)
    full=np.linalg.svd(np.vstack([A,Y]),compute_uv=False)
    sigA=Avals[-1]/Avals[0]
    sigY=s[-1]/ln(Y)
    sigQ=q[-1]/q[0]
    sigBoth=full[-1]/full[0]
    strong=min(sigBoth,sigA,sigY,sigQ)>1.e-9
    # Positive weights for m extra slots. Old logits share exactly half the mass.
    P=(np.eye(m)+1./m)/4.
    logit=L+np.log(2.*P)
    K=np.linalg.lstsq(Q,np.sqrt(d)*logit,rcond=None)[0].T
    V=np.linalg.solve(P,Y-.5*A)
    gains=(Q@K.T)/np.sqrt(d)-L
    r=np.maximum(0.,gains.max(-1,keepdims=True))
    a=np.exp(-r);b=np.exp(gains-r)
    reproduced=(a*A+b@V)/(a+b.sum(-1,keepdims=True))
    rel=ln(reproduced-Y)/ln(Y)
    if strong:assert rel<1.e-9
    return dict(m=m,sigA=sigA,sigY=sigY,sigBoth=sigBoth,sigQ=sigQ,strong=int(strong),leak=ln(A@E)/ln(A),
                rel=rel,key_norm=np.max(np.linalg.norm(K,axis=-1)),val_norm=np.max(np.linalg.norm(V,axis=-1)))


def main():
    W=weights();rows=[]
    cfg=json.loads((M/'config.json').read_bytes())
    for tag in ('validation','train','noise','blank'):
        path=B/f'path-llama-{tag}-2-128-10-0.npy'
        print(path.name,'sha256',sha256(path.read_bytes()).hexdigest())
        x=np.load(path,mmap_mode='r')
        for sample in range(2):
            q,k,v=projections(x[9,sample],W,cfg);_,kp,vp=projections(x[7,sample],W,cfg)
            Q=rotary(q,1,cfg);K=rotary(k,1,cfg);Kp=rotary(kp,1,cfg)
            Y,_=att(logits(Q,K),v)
            for C in (96,112):
                sel=slice(C,127)
                K2=np.concatenate([Kp[:,:C],K[:,C:]],axis=1)
                V2=np.concatenate([vp[:,:C],v[:,C:]],axis=1)
                A,L=att(logits(Q,K2)[:,:,sel],V2)
                for g in range(3):
                    for j in (0,1):
                        pair=slice(2*j,2*j+2)
                        flat=lambda a:a[g,pair].reshape(-1,a.shape[-1])
                        result=ranks(flat(A),flat(Q[:,:,sel]),flat(Y[:,:,sel]),flat(L))
                        rows.append(dict(tag=tag,sample=sample,C=C,p=8,r=10,group=g,pair=j,**result))
    with (OUT/'an-rank.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('tag C strong/12 | min sigma(A)/norm_2(A), sigma(YP)/norm_F(Y), sigma([A;Y])/norm_2([A;Y]), sigma(Q)/norm_2(Q) | max error, K, V')
    for tag,C in dict.fromkeys((a['tag'],a['C']) for a in rows):
        r=[a for a in rows if (a['tag'],a['C'])==(tag,C)]
        assert len(r)==12
        print(tag,C,sum(a['strong'] for a in r),'|',
              *(f'{min(a[k] for a in r):.5g}' for k in ('sigA','sigY','sigBoth','sigQ')),'|',
              *(f'{max(a[k] for a in r):.5g}' for k in ('rel','key_norm','val_norm')))


if __name__=='__main__':main()
