"""Build a standalone HTML notebook out of the verified integer and decoding receipts.
From the root of predecode: PYTHONPATH=. python report/make_lab.py
"""
from pathlib import Path
import csv,gzip,json,hashlib
from intsafe.mediate_eval import gold_mnli
from intsafe.tables import labels
r=Path('report')
def receipt(path):
    d=json.loads(gzip.decompress(Path(path).read_bytes()))
    assert d['complete']
    return d
def table(path):return list(csv.DictReader(Path(path).open()))
def trace(a,g,tag):
    ids=a['metadata']['ids'] if tag=='rte' else a['ids']
    raw=a.get('outputs',{})
    ys=[g[i] for i in ids]
    if tag=='rte':
        selected=['flag','ordinary']+['perm%02d'%j for j in range(16)]+['perm00flag','widen']
        raw={k:a['runs'][k]['logits'] for k in selected}
    if tag=='zero':raw={k:raw[k] for k in ('base','lead','lead_zero','lead_residual','random','layer','layer_zero','layer_residual')}
    def winner(x):return max(range(3),key=x.__getitem__)
    v={}
    for title,z in raw.items():
        assert len(z)==len(ys) and all(len(x)==3 for x in z)
        top=[winner(x) for x in z]
        correct=sum(y==((i==1) if tag=='rte' else i) for y,i in zip(ys,top))
        v[title]=dict(pred=''.join(map(str,top)),ok=correct,logits=[[round(t,4) for t in x] for x in z])
    return dict(v=v,ids=ids,truth=ys)
def make():
    truth=gold_mnli()
    whole=dict(rte=trace(receipt('data/cpstate/cp-old.json.gz'),labels('rte'),'rte'),
               zero=trace(receipt('data/cvlocal/cv-mnli.json.gz'),truth,'zero'),
               hw=trace(receipt('data/cumeasure/cu-mnli.json.gz'),truth,'hw'))
    assert [whole[g]['v'][k]['ok'] for g,k in [('rte','flag'),('rte','ordinary'),('rte','perm00'),('zero','base'),('zero','lead'),('zero','lead_residual'),('hw','base')]]==[210,146,131,864,328,869,865]
    assert whole['rte']['v']['flag']==whole['rte']['v']['widen']==whole['rte']['v']['perm00flag']
    assert whole['zero']['ids']==whole['hw']['ids']
    arms=['base','wide','guard']
    data=table('results/cb-requests.csv')
    whole['live']=[dict(model=a['model'],trial=int(a['trial']),task=a['group'],kind=a['condition'],digits=a['digits'],w=int(a['width']),
                    rows=int(a['rows']),calls=[int(a[q+'_calls']) for q in arms],
                    time=[round(float(a[q+'_seconds']),3) for q in arms],equal=all(int(a[q+'_same']) for q in arms),
                    expected=all(int(a[q+'_exact']) for q in arms)) for a in data]
    assert len(whole['live'])==119
    assert sum(a['calls']==[12,111,12] and a['equal'] for a in whole['live'])>=42
    paired=table('results/cy-pairs.csv')
    assert sum(int(x['wrong']) for x in paired)==0 and sum(int(x['errors']) for x in paired)==2425912
    whole['pairs']=[{k:v for k,v in x.items() if k!='seconds'} for x in paired]
    from report.decoder_cards import gather
    db,cz=gather()
    if not db or not cz:raise RuntimeError('Missing completed DB or CZ files')
    whole.update(db=db,cz=cz)
    from report.additional_cards import add
    add(whole)
    if (r/'peers.json').exists():
        whole['peers']=json.loads((r/'peers.json').read_text())
        for rec in whole['peers']:
            trace_file=Path('data/dllocal')/('dl-'+rec['tag']+'.json.gz')
            assert hashlib.sha256(trace_file.read_bytes()).hexdigest()==rec['trace']
    text=(r/'lab.template').read_text().replace('@@PEERS@@',(r/'peer.template').read_text())
    for pat,content in [('@@CSS@@',(r/'lab.css').read_text()),('@@SCRIPT@@',(r/'lab.js').read_text().replace('/*PEERS*/',(r/'peer.js').read_text())),
                        ('@@DATA@@',json.dumps(whole,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c'))]:
        assert text.count(pat)==1
        text=text.replace(pat,content)
    target=r/'lab.html'
    target.write_text(text)
    print(target,len(target.read_bytes()),hashlib.sha256(target.read_bytes()).hexdigest())
if __name__=='__main__':make()
