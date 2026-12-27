"""DM — use DL audit and enforce nonoverlap and fixed source hashes."""
import json,gzip,sys
from pathlib import Path
from intsafe.batch_eval import audit,dump
def analysis(path):
    dl=json.load(gzip.open('data/dllocal/dl-smol.json.gz'))
    dm=json.load(gzip.open(path))
    assert dl['complete'] and dm['complete']
    for k in ('aligned','model','cpu','version','threads','limit','group'):assert dl[k]==dm[k]
    assert dm['graphs']['base']==dl['model']['files']['onnx/model_int8.onnx'][-1]
    def field(d,k):return {u[k] for r in d['runs'] for u in r['arms']['serial']['docs']}
    for k in ('document','ids_digest'):assert not field(dm,k)&field(dl,k)
    out,detail=audit(path,True)
    dump('results/dm-summary.csv',out);dump('results/dm-documents.csv',detail)
if __name__=='__main__':analysis(sys.argv[1] if len(sys.argv)>1 else 'data/dmlocal/dm-smol.json.gz')
