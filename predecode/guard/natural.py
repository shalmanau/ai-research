"""Replay and aggregate CE. cap=0 denotes search with no length limit."""
import csv,sys,gzip,json,os,tempfile,subprocess,shutil,time
from pathlib import Path
import numpy as np
from collections import defaultdict
from guard.data import CACHE,checksum
def win(x,n):
    if n==0:return [None,None]
    z=1.959963984540054
    a=x/n;s=1+z*z/n
    b=z*np.sqrt(a*(1-a)/n+z*z/(4*n*n))
    return max(0.,(a+z*z/(2*n)-b)/s),min(1.,(a+z*z/(2*n)+b)/s)
def aggregate(src,part):
    f=gzip.open(src,'rt')
    header=next(f).strip().split(',')
    col={k:i for i,k in enumerate(header)}
    # In file order: W=4,10,16,32 then cap=1,2,4,8,unbounded then first,recent.
    raw=[x.strip().split(',') for x in f]
    if not raw:return []
    assert len(raw)%40==0
    ext=json.loads(Path('guard/external.json').read_text()) if Path('guard/external.json').exists() else {}
    labels={0:'chat',1:'math',2:'code',3:'stem',4:'code235',5:'greedy'}
    model=ext.get(part,{}).get('model','Qwen3-8B')
    rows=[]
    for i in range(40):
        v=raw[i::40]
        ids=[a[col['id']] for a in v];first=v[0]
        if i==0:assert len(set(ids))==len(ids)
        else:assert ids==ref
        ref=ids
        key={k:first[col[k]] for k in ('tie','cap','w')}
        for r in v:assert all(r[col[k]]==u for k,u in key.items())
        data={s:np.array([int(a[j]) for a in v],dtype=np.int64) for s,j in col.items() if s not in ('tie','id')}
        assert np.all(data['guard_gap']==0)
        if key['cap']=='0':assert np.all(data['gap']==0)
        for group in [-1]+(list(np.unique(data['task'])) if i==12 and len(np.unique(data['task']))>1 else []):
            pick=np.ones(len(v),bool) if group<0 else data['task']==group
            new={k:a[pick] for k,a in data.items()}
            n=int(pick.sum());uid=np.asarray(ids)[pick]
            x=new['gap'];end=new['wide']-new['base']
            index=int(np.argmax(x))
            row=dict(source=part,model=model,group=labels.get(group,'all'),n=n,**key)
            for k in ('original','tokens','base','wide','guard','affected','repairs','oracle',
                      'unstable','base_pos','wide_pos','guard_pos'):
                row[k]=new[k].sum()
            for s,z in [('prefix',x),('final',end)]:
                count=int((z>0).sum());lo,hi=win(count,n)
                row.update({s:count,s+'_pct':100.*count/n,s+'_lo':lo*100,s+'_hi':hi*100,
                            s+'_gt1':int((z>1).sum()),s+'_max':int(max(0,z.max()))})
            row.update(truncated=int((new['original']>new['tokens']).sum()),benefit=int((end<0).sum()),
                       risky=int((new['unstable']>0).sum()),forced=int((new['repairs']>0).sum()),
                       guard_faster=int((new['guard']<new['wide']).sum()),
                       guard_slower=int((new['guard']>new['wide']).sum()),
                       lost_oracle=int((new['wide']>new['oracle']).sum()),
                       worst_drop=int(new['drop'].max()),id_worst=uid[index] if x.max()>0 else '',
                       when_peak=new['peak_at'][index] if x.max()>0 else -1)
            rows.append(row)
            if (key['tie'],key['cap'],key['w'])==('first','2','10'):
                print(part,row['group'],'n',n,'more calls at any prefix',row['prefix'],'full',row['final'],
                      'worst',row['prefix_max'],'benefit',row['benefit'],'cuts',row['truncated'],'repairs',row['forced'],flush=True)
    return rows
def save(dst,rows):
    with dst.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def run(exe,part):
    stem='ce-'+part
    dst=Path('results')/(stem+'.csv.gz');print('start',stem,time.strftime('%T'),flush=True)
    if not dst.exists():
        chunk=dst.with_suffix('.partial')
        with chunk.open('wb') as out,gzip.GzipFile(filename='',fileobj=out,mode='wb',compresslevel=5,mtime=0) as archive:
            with subprocess.Popen([str(exe),str(CACHE/(part+'.bin'))],stdout=subprocess.PIPE) as p:
                shutil.copyfileobj(p.stdout,archive,1024*1024)
                assert p.wait()==0
        chunk.replace(dst)
    print(dst,checksum(dst),flush=True)
    rows=aggregate(dst,part)
    save(Path('results')/(stem+'.summary.csv'),rows)
    return rows
def main(parts):
    allrows=[]
    with tempfile.TemporaryDirectory() as td:
        exe=Path(td)/'natural'
        subprocess.run(['g++','-std=c++17','-Wall','-O3','guard/natural.cpp','-o',str(exe)],check=True)
        subprocess.run([str(exe)],check=True)
        if not parts:parts=['dev','held','alt','t235']+[k for k in json.loads(Path('guard/external.json').read_text()) if k.startswith('h4-')]
        for part in parts:allrows.extend(run(exe,part))
        save(Path('results')/'ce-main.csv',[r for r in allrows if (r['tie'],r['cap'],r['w'])==('first','2','10')])
if __name__=='__main__':main(sys.argv[1:])
