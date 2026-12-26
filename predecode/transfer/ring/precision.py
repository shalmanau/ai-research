"""Summarize numerical agreement between saved model evaluations in different environments."""
from pathlib import Path
import csv,json
ROOT=Path('results/ring')
def read(path):return json.loads(path.read_text())

def main():
    details=[];reports=[]
    for group in ('fold','offset','commute'):
        paths=sorted((ROOT/group).glob(group+'-s*.json' if group=='commute' else group+'-*-s*.json'))
        if not paths:continue
        for path in paths:
            rec=read(path)
            if group=='commute':
                checks={split+'_'+name:check for split,vals in rec['results'].items()
                        for name,check in vals['reference'].items()}
            elif 'numerical' in rec:checks=rec['numerical']
            else:
                # The first offset checkpoints used a stricter joint 1e-4 bound on
                # window loss and accuracy. Any differing 1/256 count would have failed it.
                assert group=='offset' and rec['reference_error']<1e-4
                branches=5 if rec['mode']=='tied' else 3
                checks={str(j):dict(hit_difference=0,bpb_error=rec['reference_error'],boundaries=[])
                        for j in range(2*branches)}
            summary=dict(group=group,checkpoint=path.stem,checks=len(checks),positions=81920*len(checks),
                         hit_diff=sum(r['hit_difference'] for r in checks.values()),
                         worst_loss=max(r['bpb_error'] for r in checks.values()))
            reports.append(summary)
            for k,info in checks.items():
                for diff in info['boundaries']:
                    assert max(map(abs,diff['margins']))<1e-4
                    details.append(dict(group=group,checkpoint=path.stem,mode=k,**diff))
    for rows,file in ((reports,'precision.csv'),(details,'precision_boundaries.csv')):
        if rows:
            with (ROOT/file).open('w') as f:
                writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print('checks',sum(r['checks'] for r in reports),'count difference',sum(r['hit_diff'] for r in reports),
          'max bpb',max(r['worst_loss'] for r in reports))
    for item in details:print(item)

if __name__=='__main__':main()
