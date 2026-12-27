"""Exploratory sensitivity after observing score resolution issues."""
from recheck import *
src=Path('local/raim-audit-src/verdicts/lp_probe')
out=Path(__file__).parent/'results'
all_panels={}; errors=[]
for f in sorted(src.glob('*_v3_panel.jsonl.gz')):
    d,m=f.stem.split('_lp')
    table=read(f)
    key='base' if 'base' in m else 'inst'
    all_panels[d,key]=table
    for issuer,p in table.prob_yes.items():
        errors.append(dict(source=d,panel=key,issuer=issuer,n=len(p),boundary=int(p.isin([0,1]).sum()),unique=p.nunique(),ties=int((p==.5).sum())))
err=pd.DataFrame(errors)
err.to_csv(out/'resolution.csv',index=False)
err['rate']=err.boundary/err.n
print(err.groupby('issuer').agg({'rate':['mean','max'],'boundary':'sum','n':'sum'}))
# Remove whole families rather than dropping the censored items.
rows=[]
for cutoff in [1.01,.95,.50,.1,.05,.01]:
    good=err.groupby('issuer').rate.max()
    good=good[good<cutoff].index.to_list()
    if len(good)<2:continue
    for (d,key),table in all_panels.items():
        t=table.loc[:,table.columns.get_level_values(1).isin(good)]
        a,_=decompose(t); p=paired(t)
        rows.append(dict(source=d,panel=key,cutoff=cutoff,kept=','.join(good),judges=len(good),
                         paired_cor=p['cor'] if p else None,coin_cor=p['coin_cor'] if p else None,
                         paired_error=p['error'] if p else None,**a))
df=pd.DataFrame(rows)
df.to_csv(out/'ablate_boundary.csv',index=False)
delta=df.groupby(['cutoff','panel']).mean(numeric_only=True)
print((delta.xs('inst',level=1)-delta.xs('base',level=1)).round(5).to_string())
print(df[['cutoff','kept']].drop_duplicates().to_string(index=False))
