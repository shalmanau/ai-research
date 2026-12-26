"""Independent check of the strongest real one-cut failures. No text or token IDs written."""
from guard.crosscheck import records
from guard.online import Table,Session
from guard.data import CACHE
import csv,sys,json
from pathlib import Path
import numpy as np
def check(part,w):
    table=Table(CACHE/'table.bin')
    name=f'results/bz-reset{w}' if part=='dev' else f'results/bz-{part}-reset{w}'
    with open(name+'.summary.csv') as f:
        worst=[x for x in csv.DictReader(f) if x['alt']=='zeroID' and x['base'] in ('always','fused','deep','bank')]
    chosen={x['uid'] for x in worst}
    keep={i:(p,y) for g,i,p,y in records(part) if i in chosen}
    out=[]
    for row in worst:
        p,y=keep[row['uid']]
        u,j=int(row['start']),int(row['cut'])
        answer={}
        for test in ('original','restart','residual'):
            session=Session(row['base'],p,table,w)
            a=0;ends=[];need=None
            while a<len(y):
                q=session.plan()
                if test!='original':
                    if a==u:
                        assert j>=1 and q[:j]==y[a:a+j]
                        need=q[j:];q=q[:j-1]
                    elif a==u+j and test=='residual':q=need
                k=0
                while k<len(q) and a+k<len(y) and q[k]==y[a+k]:k+=1
                b=min(len(y),a+k+1)
                session.commit(y[a:b],b==len(y))
                a=b;ends.append(b)
            answer[test]=ends
        assert u==0 or u in answer['original']
        assert u+j not in answer['original'] and u+j in answer['restart']
        assert len(answer['original'])+1==len(answer['residual'])
        pts=np.arange(1,len(y)+1)
        def diff(k):return np.searchsorted(answer[k],pts)-np.searchsorted(answer['original'],pts)
        peak=int(diff('restart').argmax())+1
        assert diff('restart').max()==int(row['max_prefix']) and diff('residual').max()==1
        save=dict(uid=row['uid'],policy=row['base'],width=w,cut_at=u,issue=j,first_worst_prefix=peak,
                  max_excess=int(diff('restart').max()),length=len(y),passes={k:len(e) for k,e in answer.items()},
                  ends={k:[a for a in e if u<a<=peak+w+1][:50] for k,e in answer.items()})
        print(row['base'],save['max_excess'],save['passes'])
        out.append(save)
    Path(name+'.examples.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':check(sys.argv[1],int(sys.argv[2]))
