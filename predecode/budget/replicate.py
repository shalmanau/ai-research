"""Independently replay saved predictions on CPU using every trained checkpoint."""
from compare import ARMS,SEEDS,DEPTHS
from train import digest,Decoder,Config,Path,t,np,hashlib,F,dump,json
from tokenizers import Tokenizer
def verify(d='data/learnloop',out='results/ad-replicate.csv'):
    t.set_num_threads(1)
    d=Path(d)
    source=json.loads((d/'corpus.json').read_text())
    val=Path('cache/budget/val.parquet')
    if not val.exists():
        from corpora import source as fetch
        val=fetch('val')
    from corpora import documents
    assert hashlib.file_digest(val.open('rb'),'sha256').hexdigest()==source['source_val']
    tok=Tokenizer.from_file('budget/stories4096.json')
    eos=tok.token_to_id('<eos>')
    prev=[]
    for p in documents(val):
        prev.extend(tok.encode(p,add_special_tokens=False).ids)
        prev.append(eos)
        if len(prev)>=source['validation_tokens']:break
    raw=np.array(prev[:source['validation_tokens']],'<u2')
    assert hashlib.sha256(raw.tobytes()).hexdigest()==source['validation_digest']
    ix=np.array([0,31,109,510])
    a=(ix[:,None]+256)*128+np.arange(129)[None,:]
    u=t.tensor(raw[a].astype('int64'))
    rows=[]
    for seed in SEEDS:
        for arm in ARMS:
            name=f'{arm}-{seed}';mode=arm.split('-')[0]
            m=Decoder(Config()).eval()
            m.load_state_dict(t.load(d/(name+'.pt'),map_location='cpu',weights_only=True))
            assert digest(m)==json.load((d/(name+'.json')).open())['result']
            with np.load(d/(name+'-eval.npz')) as track,t.inference_mode():
                for k in (3,6,9,16):
                    y=m(u[:,:-1],k,mode)
                    z=y.logsumexp(-1)-y.gather(2,u[:,1:,None]).squeeze(2)
                    truth=y.argmax(-1)==u[:,1:]
                    r=track[f"primary-{k}-{0 if mode in ('free','fixed') else k}"][ix]
                    err=np.max(abs(z.double().mean(1).numpy()-r[:,0]))
                    miss=int(np.round(abs(truth.double().sum(1).numpy()-128*r[:,1])).sum())
                    rows.append(dict(net=name,k=k,samples=len(ix),positions=truth.numel(),max_error=err,accuracy_count_discrepancy=miss))
                    assert np.isfinite(err) and err<1.e-4 and miss<=1,(rows[-1])
            print(name,max(r['max_error'] for r in rows[-4:]),flush=True)
    dump(Path(out),rows)
    print('rows',len(rows),'positions',sum(r['positions'] for r in rows),'max NLL error',max(r['max_error'] for r in rows),'accuracy discrepancies',sum(r['accuracy_count_discrepancy'] for r in rows))
if __name__=='__main__':verify()
