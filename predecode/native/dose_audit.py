"""Frozen vector, independent reconstruction, passage-paired inference and time-response curves."""
from panel_stats import *
def verify_packet(root=Path('reports/native')):
    p=(root/'dose/dose.f32').read_bytes()
    assert len(p)==528 and hashlib.sha256(p).hexdigest()=='a9e34368871879fee13f4e240c64449134d88bb8ace61fce5053329a6f1b9965'
    g=np.load(root/'transmit/noise24.npz')
    r=np.r_[g['V'][:3,0,1].astype('d').mean(0),g['weight'][:3,0,4:8].astype('d').mean(0)]
    assert np.array_equal(np.frombuffer(p,'<f4'),r.astype('<f4'))
    # Build the actual bias via NumPy and the projection saved by PyTorch for this pilot.
    original=root.parents[1]/'cache/native/LoopLM-Llama3Arch-2x10-Muon/model.safetensors'
    if original.is_file():
        with original.open('rb') as f:
            n=int.from_bytes(f.read(8),'little')
            info=json.loads(f.read(n))['model.layers.layers.0.self_attn.o_proj.weight']
            assert info['dtype']=='BF16' and info['shape']==[1536,1536]
            a,b=info['data_offsets'];f.seek(8+n+a)
            W=(np.frombuffer(f.read(b-a),'<u2').astype('uint32')<<16).view('float32').reshape(1536,1536)
        c=(r[-4:,None]*r[:128]).flatten()
        q=W[:,512:1024].astype('d')@c
        v=np.load(root/'single-delta/basis.npz')['same'][0,0]
        rel=np.linalg.norm(q-v)/np.linalg.norm(q)
        print('packet bytes',len(p),'relative bias reproduction',rel)
        assert rel<1e-5
def panel(folder,tag,smoke=False):
    meta=json.load(open(folder/(tag+'.json')))
    src=json.load(open('reports/native/dose/sources.json'))
    assert meta['ids']==src[tag]
    if tag=='book':
        assert meta['book_offsets']==src['book_offsets']
        ids={k for k,_ in meta['book_offsets']}
        assert len(ids)==32 and not ids.intersection(set(src['excluded']))
    else:
        saved=json.load(open('data/hstart/manifest.json'))['input'][tag+'_extra']
        assert meta['ids']==saved['ids_sha'] and meta['clusters']==digest(saved['clusters']) and meta['rows']==digest(saved['rows'])
    table=list(csv.DictReader(open(folder/(tag+'.csv'))))
    data={}
    with np.load(folder/(tag+'.npz'),allow_pickle=False) as g:
        raw=g['stats'];keys=list(g['keys'])
        assert len(keys)==len(table)==len(raw)==(42 if smoke else 51)
        n=32 if tag=='book' else 48
        shape=(1,11) if smoke else (n,123)
        for k,r,w in zip(keys,table,raw):
            assert k==r['method']+'@'+r['k'] and k not in data
            a=convert(w[...,:4],shape)
            assert np.isfinite(w).all() and np.abs(w[...,4]).max()<=1.00001
            np.testing.assert_allclose(np.r_[a.mean(0),w[...,4].mean(dtype='d')],[float(r[i]) for i in ['agree','accuracy','nll','kl','cos']],atol=2.e-8)
            data[k]=a
    assert np.max(np.abs(data['0@10'][:,3]))<1.e-5
    print(tag,len(table),'aggregates',shape)
    return data
def dev(root=Path('reports/native/dose')):
    rows=list(csv.DictReader(open(root/'dev.csv')))
    with np.load(root/'dev.npz') as g:
        assert len(g['stats'])==len(rows)==len(g['methods'])==9*15
        for w,q,r in zip(g['stats'],g['methods'],rows):
            assert list(q)==[r['method'],r['k']]
            y=convert(w[...,:4],(4,123))
            np.testing.assert_allclose(y.mean(0),[float(r[i]) for i in ('agree','accuracy','nll','kl')],atol=2e-8)
    for r in sorted(set(float(v['method']) for v in rows)):
        selection=[v for v in rows if float(v['method'])==r]
        low=min(selection,key=lambda v:float(v['kl']))
        print('dev',r,low['k'],round(float(low['kl']),4))
def compare(folder=Path('data/pulse')):
    effects=[];ratios=[];panelrows=[];curves=[];main=[]
    for src in ('book','test','news'):
        scores=panel(folder,src);n=len(scores['0@10'])
        draws=counts(n,seed=691734)
        panelrows.extend(summary(src,scores,draws,n*123))
        def pair(a,b):
            v=list(effect(src,scores,draws,a,b))
            effects.extend(v)
            return v
        r=relative(src,scores,draws,'0@8','3@8',None,.6);ratios.append(r)
        positive=pair('3@8','0@8')[2]
        slow1=pair('-3@12','0@12')[3];slow2=pair('-3@12','-3@10')[3]
        for alt in scores:
            if alt.endswith('@8') and alt not in ['0@8','3@8']:pair('3@8',alt)
        for beta,k in [('-3',12),('-1.5',11),('1.5',9),('3',8),('4.5',7)]:
            if k not in (8,12):pair(beta+'@'+str(k),'0@'+str(k))
            pair(beta+'@'+str(k),'0@10')
        path=[]
        for beta in ['-3','-1.5','0','1.5','3','4.5']:
            A=np.stack([scores[f'{beta}@{k}'] for k in range(7,13)])
            center=A.mean(1)
            opt=np.argmin(center[:,3])+7
            tboot=np.argmin(draws@A[:,:,3].T,1)+7
            path.append(opt)
            curves.append(dict(src=src,beta=beta,nearest=opt,lo=np.quantile(tboot,.025),hi=np.quantile(tboot,.975),
                    min_nll=7+np.argmin(center[:,2]),max_acc=7+np.argmax(center[:,1]),max_match=7+np.argmax(center[:,0]),
                    **{f'kl{k}':center[k-7,3] for k in range(7,13)}))
        print(src,'nearest',path,'KL improvement at 12 vs raw and same bias at 10',round(slow1['improve'],5),round(slow2['improve'],5))
        main.append(dict(src=src,n=n,share=r['share'],lo=r['lo'],hi=r['hi'],nll=positive['improve'],nll_lo=positive['lo'],
                     nll_hi=positive['hi'],passed=int(r['share']>=.6 and positive['lo']>0),slow_vs12=slow1['improve'],slow_vs10=slow2['improve'],
                     delayed=int(min(slow1['improve'],slow2['improve'])>0),monotone=int(np.all(np.diff(path)<=0)),
                     strict=int(np.all(np.diff(path)<0))))
    for name,data in [('trace',panelrows),('effects',effects),('shares',ratios),('curves',curves),('primary',main)]:
        save('results/at-'+name+'.csv',data)
if __name__=='__main__':
    verify_packet()
    if 'smoke' in sys.argv:panel(Path('reports/native/pulse-trial'),'test',True)
    elif 'dev' in sys.argv:dev()
    else:compare()
