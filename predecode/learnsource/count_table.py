"""Reconstruct the small n-gram training input only, from archived coordinates and public CBT."""
from external import *
import csv,io

SEG=HERE/'segments'

def reconstruct():
    desc=json.loads((SEG/'material.json').read_text())
    assert sha(SEG/'cases.csv')==desc['sha']
    file='books-valid.parquet'
    source=CBT+'raw/validation-00000-of-00001.parquet'
    books=list(parquet(source,file))
    assert sha(CACHE/file)==desc['validation_sha']
    assert [r['title'] for r in books]==desc['train_titles']
    tokens=[TOK.encode(' '.join(r['content'].split()),add_special_tokens=False).ids for r in books]
    with (SEG/'cases.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['part']=='train']
    values=[];groups=[]
    for j,item in enumerate(rows):
        assert j==int(item['row'])
        begin=int(item['offset'])
        line=tokens[int(item['document'])][begin:begin+T+1]
        assert len(line)==T+1 and rowhash(line)==item['sha']
        values.append(line);groups.append(int(item['group']))
    assert len(values)==desc['train']['n']
    out=io.BytesIO()
    np.savez_compressed(out,tokens=np.asarray(values,np.int16),topic=np.asarray(groups))
    binary=out.getvalue()
    path=CACHE/'segment-train.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as actual:
            assert np.array_equal(values,actual['tokens']) and np.array_equal(groups,actual['topic'])
    else:path.write_bytes(binary)
    print('verified',len(values),'windows, source',desc['validation_sha'],'same archive bytes',
          desc['train']['sha']==hashlib.sha256(binary).hexdigest())
if __name__=='__main__':reconstruct()
