"""Recompute the four 48-block experiments in aelmfp. Each has its own output key."""
from audit_measured import audit,record
from pathlib import Path
import csv
if __name__=='__main__':
    out=[]
    for group,stem in [('qwen','q05'),('weights','q05-via-qbase'),('q15','q15'),('sm17','sm17')]:
        root=Path('data/aelmfp/paired',group)
        audit(root,stem,prefix='cx-')
        for d in ['test','x-ru']:
            rows={r['method']:r for r in csv.DictReader(open('results/cx-output-audit-'+stem+'.csv')) if r['dataset']==d}
            for locale in ['news','sber']:
                a=rows[locale+'-cascade']
                summary=dict(target=stem,calibration=locale,test=d,agree=float(a['agree']),native=float(rows['native']['accuracy']),
                      damaged=float(rows['broken']['accuracy']),recovered=float(a['accuracy']),kl=float(a['kl']),
                      nll_cost=float(a['nll'])-float(rows['native']['nll']),refine=float(rows[locale+'-refine']['agree']))
                out.append(summary)
                print(stem,locale,d,*(round(summary[k],3) for k in ('agree','native','damaged','recovered','kl','refine')))
    record('results/cx-summary.csv',out)
