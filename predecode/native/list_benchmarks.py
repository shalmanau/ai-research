"""Public data inventory for validation plans. Does not read test labels."""
import requests,sys
def get_config(x):
    p=requests.get('https://huggingface.co/api/datasets/'+x,timeout=30)
    if not p.ok:return x,p.status_code,[],None
    z=p.json()
    return x,z['sha'],[f['rfilename'] for f in z['siblings'] if f['rfilename'].endswith(('.parquet','.jsonl','.jsonl.gz'))][:16],z.get('cardData',{}).get('license')
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    for a in ThreadPoolExecutor(4).map(get_config,sys.argv[1:]):print(a)
