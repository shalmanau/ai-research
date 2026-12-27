from pathlib import Path
import csv,hashlib
with open('logs/runs.csv','w') as f:
    w=csv.writer(f);w.writerow(['start_utc','job','status','sha256','accelerator_requested'])
    for line in Path('logs/kaggle.txt').read_text().splitlines():
        day,h,job,remote,sha=line.split()
        assert hashlib.sha256(Path('runs',job+'.py').read_bytes()).hexdigest()==sha
        w.writerow([day+' '+h,job,Path('logs',job+'.txt').read_text().split()[-1],sha,'T4' if job in ['cqgpu','cmgpu','ccgpu','cbgpu','btpilot','visiongrid','btfit','bttest','btlarge','pilot','base','tatoeba','expand','folddev','lmcompare','ncbench','ncdev','nclock','nfirst','learnloop','nforge','afinfer','aelm','aelmfp','clocklab','compact','distant','fired','words','langpairs','ourobench'] else ('TPU v5e-8' if job in ['jprobe','jbig'] else 'CPU')])
