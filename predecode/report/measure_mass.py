"""Read the one-token reference for just the DG certificate documents.
For comparison in the offline lab. Run with PYTHONPATH=. after obtaining DG and CZ.
"""
from pathlib import Path
import numpy as np
import sys,json,gzip
from intsafe.decoder import inputs,session,forward,blank,record,state_hash,top
from intsafe.mass import selfprob,TEMPS
def go(tag,root='AUTO',scratch='NONE'):
    base=Path('data')
    dg=json.load(gzip.open(base/'dglocal'/('dg-'+tag+'.json.gz')))
    cz=json.load(gzip.open(base/'czlocal'/('cz-'+tag+'.json.gz')))
    assert dg['complete'] and dg['temperatures']==TEMPS and dg['model']==cz['model']
    assert dg['cpu']==cz['cpu']
    model,cfg,tok,items,blob=inputs(tag,32,192,None if root=='AUTO' else root)
    assert model==dg['model']
    if scratch=='NONE':
        net=session(blob,True,1);E=blank(net,cfg)
    del blob
    refs=[]
    for z in dg['proofs']:
        num=z['i'];q=dg['runs'][num];r=cz['runs'][num]
        j,ids=items[num]
        assert q['document']==z['document']==r['document']==j
        if scratch=='NONE':
            l,C,_=forward(net,E,ids[:32],True);assert int(l[-1].argmax())==q['a']
            ref=forward(net,C,[q['a']])[0][0]
        else:
            with np.load(Path(scratch)/(str(j)+'.npz'),allow_pickle=False) as archive:
                C={k:archive[k] for k in archive if k!='refs'};ref=archive['refs'][0]
        assert state_hash(C)==r['digest']==q['state'] and record(ref)==r['serial'][0]
        terms=q['offers']+q.get('more',[]);idx=[v['b'] for v in terms]
        assert top(ref,len(idx))==idx
        want=[tok.decode([t],skip_special_tokens=False) for t in idx]
        assert want[:3]==q['names']
        probabilities=[selfprob(ref,t) for t in idx]
        y=np.sum(np.array(probabilities[:3]),axis=0)
        assert np.allclose(y,q['causal'],atol=1e-14,rtol=0.)
        print(tag,j,len(terms),sum(a[0] for a in probabilities))
        refs.append(dict(id=j,tag=tag,sha=record(ref)['hash'],names=want,ids=idx,p=probabilities))
    Path('report','reference-'+tag+'.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':go(*sys.argv[1:])
