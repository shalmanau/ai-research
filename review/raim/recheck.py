"""Independent R1 check using direct grouped residuals. See protocol.md.
Usage from repo root: python review/raim/recheck.py local/raim-audit-src/verdicts/lp_probe
"""
from pathlib import Path
import argparse, hashlib, json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def read(f):
    df = pd.read_json(f,lines=True,precise_float=True)
    assert (df.scorer=='v3_constrained').all()
    assert df.condition.nunique()==1 and df.condition.iloc[0] in ('def_on','claimcheck')
    if 'frame' in df:assert (df.frame==df.condition).all()
    assert df.prob_yes.between(0,1).all()
    assert ((df.pred==0)==(df.prob_yes>=.5)).all() or (
        (df.prob_yes==.5)|((df.pred==0)==(df.prob_yes>.5))).all()
    df['issuer']=df.model.str.split('/').str[0]
    table=df.pivot(index=['row_id','uid','gold'],columns='issuer',values=['prob_yes','pred'])
    assert not table.isna().any().any() and table.shape[1]==16
    return table.sort_index()
def reduce_pairs(a,mask):
    return float(np.mean(a[mask]))

def decompose(table):
    y=table.index.get_level_values('gold').to_numpy()
    errors=(table.pred.to_numpy()!=y[:,None]).astype(float)
    means=errors.mean(axis=0)
    between=np.empty_like(errors)
    rank_corr=[]
    for label in [0,1]:
        subset=y==label
        between[subset]=errors[subset].mean(axis=0)-means
        ranks=rankdata(table.prob_yes.to_numpy()[subset],axis=0,method='average')
        rank_corr.append(paircorr(ranks))
    raw=errors-means
    resid=raw-between
    std=raw.std(axis=0)
    ok=np.triu((std[:,None]*std[None,:])>0,1)
    raw/=np.where(std>0,std,1)
    resid/=np.where(std>0,std,1)
    between/=np.where(std>0,std,1)
    r=raw.T@raw/len(y)
    w=resid.T@resid/len(y)
    b=between.T@between/len(y)
    assert np.max(np.abs(w+b-r))<1e-10
    # Influence of re-estimated class means cancels in centered products.
    i,j=np.where(ok)
    sq=.5*(raw[:,i]**2+raw[:,j]**2)
    influence=[]
    for v,z in [(raw,r),(resid,w)]:
        influence.append(np.mean(v[:,i]*v[:,j]-sq*z[i,j],axis=1))
    inf=np.stack(influence,axis=-1)
    assert np.max(abs(inf.mean(0)))<1e-10
    return {'raw':reduce_pairs(r,ok),'within':reduce_pairs(w,ok),'between':reduce_pairs(b,ok),
            'rank':np.mean(rank_corr),'pairs':int(ok.sum()),'n':len(y)},inf

def paircorr(scores,inc=None):
    v=scores-scores.mean(0)
    cov=v.T@v/len(v)
    sd=np.sqrt(np.diag(cov)+(0 if inc is None else inc))
    denom=sd[:,None]*sd[None,:]
    i,j=np.where(np.triu(denom>0,1))
    return np.mean(cov[i,j]/denom[i,j]) if len(i) else np.nan

def paired(table):
    p=table.prob_yes.reset_index().drop(columns=['uid'])
    c=p.groupby(['row_id','gold']).size().unstack().fillna(0)
    ids=c.index[(c[0]==1)&(c[1]==1)]
    if len(ids)<100:return None
    good=p[p.row_id.isin(ids)].set_index(['gold','row_id']).sort_index()
    gap=(good.loc[0]-good.loc[1]).to_numpy()
    incorrect=(gap<0).astype(float); tied=(gap==0)
    e=incorrect+.5*tied
    return dict(n=len(ids),error=e.mean(),cor=paircorr(e),coin_cor=paircorr(e,tied.mean(axis=0)*.25),
                ties=tied.mean(),four=(incorrect.sum(1)>=4).mean(),unanimous=(incorrect.sum(1)==8).mean())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('--compare',type=Path)
    parser.add_argument('--dest',type=Path,default=Path(__file__).parent/'results')
    args=parser.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(410)
    stats=[]; pairs=[]; ids={}; draws=[]
    for f in sorted(args.input.glob('*_lpbase_v3_panel.jsonl.gz')):
        name = f.name.split('_lpbase')[0]
        files=[f,f.with_name(f.name.replace('lpbase','lpinst'))]
        for file in files:
            ids[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
            if args.compare:assert file.read_bytes()==(args.compare/file.name).read_bytes()
        a,b=map(read,files)
        assert a.index.equals(b.index) and a.columns.equals(b.columns)
        for omit in ['none']+list(a.pred.columns):
            q=[]
            for tag,t in zip(['base','inst'],[a,b]):
                if omit!='none':t=t.drop(omit,axis=1,level=1)
                est,inf=decompose(t);q.append(inf)
                stats.append(dict(source=name,panel=tag,omit=omit,**est))
                if omit=='none':
                    paired_row=paired(t)
                    if paired_row is not None:pairs.append(dict(source=name,panel=tag,**paired_row))
            if omit=='none':
                row=pd.DataFrame(q[1]-q[0],index=a.index.get_level_values('row_id')).groupby(level=0).sum().to_numpy()/len(a)
                draws.append((rng.exponential(size=(4000,len(row)))-1)@row)
    assert len(ids)==16
    summary=pd.DataFrame(stats)
    delta=summary[summary.panel=='inst'].set_index(['source','omit']).drop(columns='panel')-summary[summary.panel=='base'].set_index(['source','omit']).drop(columns='panel')
    full=delta.xs('none',level='omit')
    avg=full.mean()
    summary.to_csv(args.dest/'decomposition.csv',index=False)
    (args.dest/'sha256.json').write_text(json.dumps(ids,indent=2)+'\n')
    print(full.round(5))
    print('Leave one family out, macro changes\n',delta.groupby('omit').mean().round(5))
    print('Leave one source out extrema\n',((full.sum()-full)/(len(full)-1)).agg(['min','max']).round(5))
    dr,dw=(np.mean(draws,axis=0)+[avg.raw,avg.within]).T
    bounds={}
    for k,x in {'raw':dr,'within':dw,'between':dr-dw,'B-.75raw':.25*dr-dw}.items():
        bounds[k]=np.quantile(x,[.025,.975]).tolist()
    print('paired cluster multiplier',bounds)
    (args.dest/'multiplier.json').write_text(json.dumps(bounds,indent=2)+'\n')
    pairdf=pd.DataFrame(pairs)
    pairdf.to_csv(args.dest/'paired.csv',index=False)
    print(pairdf.round(5).to_string(index=False))
    print(pairdf.groupby('panel').mean(numeric_only=True).round(5))
if __name__=='__main__':main()
