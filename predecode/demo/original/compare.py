"""Compare all 2,693,376 logits of the standalone decoder to PyTorch FP32."""
from pathlib import Path
import numpy as np,csv,sys
ROOT=Path('cache/original')
def compare():
    rows=[]
    for key in ('10','8','12','beta3@8','beta-3@12','lead@8','wait1'):
        for ext,sz in [('bin',128256),('hidden',1536)]:
            v=np.fromfile(ROOT/f'{key}.{ext}',dtype='<f4').reshape(3,sz)
            for i,a in enumerate(v.astype('d')):
                b=np.fromfile(ROOT/f'js/{i}-{key}.{ext}',dtype='<f4').astype('d')
                assert a.shape==b.shape==(sz,) and np.isfinite(a+b).all()
                rel=np.linalg.norm(a-b)/np.linalg.norm(a)
                peak=np.max(abs(a-b))
                top1=a.argmax()==b.argmax()
                rows.append(dict(prompt=[0,12,22][i],variant=key,kind='logits' if ext=='bin' else 'hidden',
                    count=sz,relative_l2=rel,max_abs=peak,rmse=np.mean((a-b)**2)**.5,top1=int(top1)))
    out=Path('results/lab-browser.csv')
    with out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for k in ('logits','hidden'):
        z=[x for x in rows if x['kind']==k]
        print(k,sum(x['count'] for x in z),'max abs',max(x['max_abs'] for x in z),
              'max rel',max(x['relative_l2'] for x in z),'top1',sum(x['top1'] for x in z),'/',len(z))
    assert all(x['relative_l2']<2e-5 and (x['kind']!='logits' or x['top1']) for x in rows)
if __name__=='__main__':compare()
