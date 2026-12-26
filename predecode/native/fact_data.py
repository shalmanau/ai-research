"""BS. Frozen public factual recall sources. Do not execute data repository code."""
from texts import download,sha,Path,BASE,pq,np
import json,csv,hashlib,sys
RESOURCES={
    'trace':('NeelNanda/counterfact-tracing','c945b082ca08d0a8f3ba227fb78404a09614c36e','data/train-00000-of-00001-36693f2cad948c42.parquet'),
    'cf':('azhx/counterfact','c01c413f856ee38f5c080c9fc5e87aff478e2ff9','data/test-00000-of-00001-bacb83500fca49a9.parquet'),
    'countries':('Narmeen07/factual-recall-countries','937522a8ff9c7b36323623aaf36785df4707d2a3','data/train-00000-of-00001.parquet'),
    'recall':('mfirth/factual-recall','97ebf01136b0720dc12d757ae41f12af4532615d','data/train-00000-of-00001.parquet'),
    'popqa':('akariasai/PopQA','098765c79ea10a2cb19c828324e33281b8336ec0','test.tsv'),
    'trex':('relbert/t_rex','a17a37e5e4abde4c6a920d1ca9abfd18b1356c07','data/t_rex.filter_unified.test.jsonl'),
}
def local(tag):
    name,rev,part=RESOURCES[tag]
    return download(f'https://huggingface.co/datasets/{name}/resolve/{rev}/{part}',BASE/('facts-'+tag+Path(part).suffix))
def data(tag):
    path=local(tag)
    if path.suffix=='.tsv':
        with path.open() as f:return list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
    if path.suffix=='.jsonl':
        return [json.loads(k) for k in path.read_text().splitlines()]
    return pq.read_table(path).to_pylist()
def peek():
    for k in ('countries','recall','trace','cf','popqa','trex'):
        rows=data(k)
        print(k,len(rows),sha(local(k)),list(rows[0]),flush=True)
        print(str(rows[0])[:410],flush=True)
if __name__=='__main__':peek()
