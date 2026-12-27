from pathlib import Path
import numpy as np
import pandas as pd
from .runs import repair
from .sparse import elementary,sharp_capped
from .evaluate import SOURCES,prep

def compare(src):
    with np.load(Path('local/e1')/(src+'.npz')) as file:raw,truth,u=prep(dict(file))
    q=repair(raw)
    df=pd.read_csv(Path('local/e1scores')/(src+'-bounds.csv.gz'))
    np.testing.assert_array_equal(df.actual.to_numpy(),truth[:,0,3])
    full=df[['lo','hi']].to_numpy()
    points={'adj':df[['lo2','hi2']].to_numpy(),'elementary':elementary(q,4)}
    for cap in [4,5,8,16]:
        points['K'+str(cap)]=sharp_capped(q,cap,4)
        if cap in [4,5]:points['one'+str(cap)]=sharp_capped(q,cap,4,zero_memory=2)
    points['full']=full
    np.testing.assert_allclose(full,points['K16'],atol=1.e-8)
    for name,b in points.items():
        assert (b[:,0]<=full[:,0]+1.e-8).all() and (b[:,1]>=full[:,1]-1.e-8).all()
        df[name+'_width']=b[:,1]-b[:,0]
        df[name+'_fixed']=((b[:,0]>=.2)|(b[:,1]<.2))
    df['source']=src
    return df

if __name__=='__main__':
    dest=Path(__file__).parent/'results'
    scores=[]
    for src in SOURCES:
        results=compare(src)
        scores.append(results)
        print(src,flush=True)
    table=pd.concat(scores)
    view=table[['source']+[c for c in table if c.endswith(('_fixed','_width'))]]
    view.groupby('source').mean().to_csv(dest/'sparse.csv')
    print(view.mean(numeric_only=True).round(5).to_string())
    print('vs elementary',1-table.full_width.mean()/table.elementary_width.mean())
    print('ambiguous',view[~table.adj_fixed].mean(numeric_only=True).round(5).to_string())
