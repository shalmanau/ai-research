"""Frozen AT pulse, trajectory geometry only. Run at project root after native.clockwork.stash.
No model execution other than block 0 attention, no gradients, no downloads.
"""
from check_an import B,M,OUT,weights,projections,rotary,logits,att,sha256,json,np,csv,Path
ROOT=Path('reports/native')
P_SHA='a9e34368871879fee13f4e240c64449134d88bb8ace61fce5053329a6f1b9965'
def setup():
    with (M/'model.safetensors').open('rb') as f:
        n=int.from_bytes(f.read(8),'little');h=json.loads(f.read(n))
        d=h['model.layers.layers.0.self_attn.o_proj.weight']
        assert d['dtype']=='BF16' and d['shape']==[1536,1536]
        a,b=d['data_offsets'];f.seek(8+n+a)
        val=f.read(b-a);print('o sha256',sha256(val).hexdigest())
        o=(np.frombuffer(val,dtype='<u2').astype('uint32')<<16).view('float32').astype('d').reshape(1536,1536)
    packet=(ROOT/'dose'/'dose.f32').read_bytes()
    assert sha256(packet).hexdigest()==P_SHA
    info=np.frombuffer(packet,'<f4').astype('d')
    u,w=info[:128],info[128:]
    op=np.einsum('rgh,g->rh',o[:,512:1024].reshape(1536,4,128),w)
    d=op@u
    saved=np.load(ROOT/'single-delta'/'basis.npz')['same'][0,0]
    err=np.linalg.norm(d-saved)/np.linalg.norm(d)
    assert err<1.e-5
    rng=np.random.default_rng(440021)
    null=np.stack([rng.permutation(u) for _ in range(256)])@op.T
    controls=unit(null)*np.linalg.norm(d)
    print('packet norm',np.linalg.norm(d),'relative error',err)
    return o,d,controls

def field(x,W,cfg,O):
    q,k,v=projections(x,W,cfg)
    l=logits(rotary(q,0,cfg),rotary(k,0,cfg))
    a,_=att(l,v)
    u=a.transpose(2,0,1,3).reshape(len(x),1536)
    return x.astype('d')+u@O.T

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def stat(x,y,d,C,src,j):
    x=x.reshape(-1,1536);y=y.reshape(-1,1536)
    delta=y-x;m=delta.mean(0)
    dv=float(d@d);norm0=np.linalg.norm(x,axis=1)
    m2=float(np.mean((delta*delta).sum(-1)))
    controls=(6*(C@m)-9*dv)/m2
    bet=float(d@m)/dv
    def gain(x,y,u):return 1.-np.sum((u-y)**2)/np.sum((x-y)**2)
    a,b=unit(x),unit(y)
    z=x+3*d
    value=gain(x,y,z)
    np.testing.assert_allclose(value,(6*d@m-9*dv)/m2,atol=2.e-11)
    row_cos=unit(delta)@unit(d)
    radial=(a@unit(d))**2
    read_ratio=np.linalg.norm(z,axis=1)/norm0
    return dict(src=src,j=j,n=len(x),gain3=value,gain1=gain(x,y,x+d),
                gain3_unit=gain(a,b,unit(z)),gain1_unit=gain(a,b,unit(x+d)),
                mean_cos=float(unit(d)@unit(m)),row_cos_mean=row_cos.mean(),
                best_beta=bet,best_d=bet*bet*dv/m2,best_constant=float(m@m)/m2,
                rel_radial_energy=radial.mean(),median_radial_energy=np.median(radial),
                rel_size=np.sqrt(9*dv/m2),abs_beta=float(np.linalg.norm(d)),
                median_radius=np.median(read_ratio),p10_radius=np.quantile(read_ratio,.1),
                p90_radius=np.quantile(read_ratio,.9),null_q95=np.quantile(controls,.95),
                null_larger=int((controls>=value).sum()),null_med=np.median(controls))
def main():
    W=weights();O,d,C=setup()
    cfg=json.loads((M/'config.json').read_text())
    rows=[]
    for src in ('validation','train','noise','blank'):
        path=B/f'path-llama-{src}-2-128-10-0.npy'
        print(src,sha256(path.read_bytes()).hexdigest(),flush=True)
        a=np.load(path,mmap_mode='r')
        assert a.shape==(12,2,128,1536)
        z=[]
        for j in range(4,9):
            z.append(np.stack([field(a[j-1,k],W,cfg,O) for k in range(2)])[:,4:127])
        z=np.stack(z)
        for t in range(3):rows.append(stat(z[t],z[t+2],d,C,src,t+4))
        rows.append(stat(z[:3],z[2:],d,C,src,'4-6'))
        print({k:round(float(v),5) for k,v in rows[-1].items() if k not in ('src','j')},flush=True)
    with (OUT/'at-local.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
