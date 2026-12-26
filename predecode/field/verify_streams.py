"""Verify extracted files before releasing the temporary, downloadable ZIP cache."""
import hashlib
from windows import *
def verify():
    rows=list(csv.DictReader(open('results/realdisp_inventory.csv')))
    assert len(rows)==len(set((r['subject'],r['condition']) for r in rows))==46
    records=[]
    for r in rows:
        p=root/('{subject}_{condition}.bin'.format(**r))
        assert p.stat().st_size==int(r['rows'])*56*4
        with p.open('rb') as f:val=hashlib.file_digest(f,'sha256').hexdigest()
        records.append(dict(path=p.name,bytes=p.stat().st_size,sha256=val))
    table('field_raw_digest',records)
    print('verified',len(records),sum(r['bytes'] for r in records))
if __name__=='__main__':verify()
