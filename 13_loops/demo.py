"""Build the offline viewer from recorded predictions and an explicit donor–recipient pair."""
from experiment import ROOT,ans,take,t,pd,np
from transfer import load,translate
from rotate import suite
import json
@t.no_grad()
def switches():
    sx,mx,rx,s,b,aa,labels=suite(False)
    rec,don=load(40),load(41)
    h=don.traj(s,b)[3]
    x=don.traj(sx,mx)[3]
    pred={}
    for key in ['direct','box','prize','identical','person']:
        u=h if key=='direct' else translate(x,rec.traj(sx,rx[key])[3],h)
        pred[key]=rec.finish(u.repeat_interleave(8,dim=0),aa,3).reshape(-1,8)
        row=pd.read_csv(ROOT/'rotate.csv').query('seed == 40 and excluded == 0 and method == @key').iloc[0]
        assert int((pred[key]==labels).all(1).sum())==row.box
        assert int((pred[key]==ans(s,b)[:,None]).all(1).sum())==row.prize
    return [dict(who=int(s[i]),slot=int(take(b[:,0],s)[i]),gift=int(ans(s,b)[i]),correct=labels[i].tolist(),
             **{k:v[i].tolist() for k,v in pred.items()}) for i in range(32)]
def sample_boxes():
    out={}
    for name in ['base','swap','noise','cold']:
        z=np.load(ROOT/f'examples_{name}.npz')
        out[name]={k:v.tolist() for k,v in z.items()}
    return out
def digits():
    ds=np.load(ROOT.parent/'12_transplant'/'mnist_14.npz')['test_sum']
    rows=json.loads((ROOT/'vision'/'demo.json').read_text())
    for r in rows:
        r.update(image=ds[r['index']].reshape(-1).tolist(),other=ds[r['donor_index']].reshape(-1).tolist())
    return rows
def language():
    s=pd.read_csv(ROOT/'text'/'sentences.csv').sort_values('id')
    m=pd.read_csv(ROOT/'text'/'margins.csv').sort_values(['id','step'])
    assert np.array_equal(s.id,np.arange(384))
    return dict(items=s[['text','opposite','same','label']].values.tolist(),
        **{k:(m[k].values>0).astype(int).reshape(-1,13).tolist() for k in ['clean','mask','subject','no_mask','same_mask','whole']})
if __name__=='__main__':
    payload=dict(a=sample_boxes(),b=switches(),c=digits(),d=language())
    page=(ROOT/'template.html').read_text()
    (ROOT/'lab.html').write_text(page.replace('/*DATA*/null',json.dumps(payload,separators=(',',':'),ensure_ascii=False)))
