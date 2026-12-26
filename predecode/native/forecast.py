"""Measure the last two angular updates without looking at the LM's predictions on text."""
from pathlib import Path
import numpy as np,csv,sys
def render():
    rows=list(csv.DictReader(open('results/bends.csv')))
    pred=[]
    for row in rows:
        model=row['model'];L=int(row['depth']);s=int(row['start'])
        folder=Path('reports/native/ydev-lee' if model=='lee' else 'data/yfirst')
        z=np.load(folder/(model+'.npz'))
        A=z['cos'][:L-s,1,:256].astype('d')
        score=np.arccos(A[-2:].min(0).clip(-1,1))*180/np.pi
        group=('ordinary' if model=='1B-Nonloop' else 'pilot' if model in ('2x10','lee') else ('other' if L<4 else 'main'))
        pred.append(dict(model=model,group=group,depth=L,coda=int(row['tail']),s=score.mean(),
                         max_angle=row['bend_deg'],strong=int(score.mean()>=30),p10=np.quantile(score,.1),p90=np.quantile(score,.9)))
    check=[r for r in pred if r['group']=='main']
    assert len(check)==10
    for row in sorted(check,key=lambda r:-r['s']):print(row['model'],round(row['s'],4),row['coda'])
    p=Path('results/first-forecast.csv')
    with p.open('w') as f:
        out=csv.DictWriter(f,fieldnames=pred[0]);out.writeheader();out.writerows(pred)
if __name__=='__main__':render()
