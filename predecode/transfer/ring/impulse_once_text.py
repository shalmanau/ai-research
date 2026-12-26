"""Verify the frozen no-search prediction on the same withheld windows as the longer search."""
from impulse_eval import *
def digest(z):return hashlib.sha256(z.astype('<i8').tobytes()).hexdigest()
@t.inference_mode()
def run(tag):
    root=OUT/tag
    info=json.loads((root/'once.json').read_text())
    mdata=json.loads((root/'eval.json').read_text())
    e=Edit(**info['choice']);main=decisions(tag)[0]
    assert info['matches']==(e==main)
    if e!=main:
        m=Full(tag)
        data,source=streams(m)
        assert source==mdata['source']
    out={}
    for split in ('noise','wiki'):
        with np.load(root/f'{split}.npz') as raw:
            names=raw['methods'].tolist()
            ref={name:score for name,score in zip(names,raw['scores'])}
        if e==main:short=ref['chosen']
        else:
            ids=data[split];assert digest(ids)==mdata['ids'][split]
            vals=[]
            for start in range(0,len(ids),4):
                u=ids[start:start+4];h=m.enter(u)
                rows={'teacher':m.roll(h,m.L)[-1],'single':m.roll(h,m.k,e)[-1]}
                vals.append(scores(m,u,rows))
            rep=np.concatenate(vals,1)
            assert np.allclose(rep[0],ref['teacher'],atol=.0002),np.abs(rep[0]-ref['teacher']).max()
            short=rep[1]
        out[split]=short
        means=[x.mean((0,1),dtype=float) for x in (ref['ordinary'],short,ref['chosen'])]
        print(tag,split,'ordinary, one pass, search',np.round(np.array(means),5),flush=True)
    np.savez_compressed(root/'once-text.npz',**out)

if __name__=='__main__':
    verify_choices()
    for tag in MODELS:run(tag)

