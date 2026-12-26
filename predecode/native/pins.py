"""Fetch the published stable and naive-loop Llama family revisions. Execute no remote code."""
from source import *
from concurrent.futures import ThreadPoolExecutor
URL='https://huggingface.co/api/collections/Mihara-bot/looplm-6adb1ec6f2a375233207cfba'
def manifest_one(name):
    t=requests.get('https://huggingface.co/api/models/'+name,params={'blobs':'true'},timeout=45)
    t.raise_for_status()
    obj=t.json()
    key=name.split('Llama3Arch-')[1].removesuffix('-Muon')
    prefix='https://huggingface.co/'+name+'/resolve/'+obj['sha']+'/'
    cfg=requests.get(prefix+'config.json',timeout=40)
    cfg.raise_for_status()
    p=BASE/name.split('/')[1];p.mkdir(exist_ok=True,parents=True)
    (p/'config.json').write_bytes(cfg.content)
    saf=[f for f in obj['siblings'] if f['rfilename'].endswith('.safetensors')]
    assert len(saf)==1
    row=cfg.json()
    print(key,row.get('model_type'),row.get('num_hidden_layers'),row.get('inference_num_loops'),flush=True)
    return key,[name,obj['sha'],saf[0]['lfs']['sha256'],saf[0]['rfilename']]
def main():
    names=sorted(i['id'] for i in requests.get(URL,timeout=45).json()['items'] if 'Llama3Arch' in i['id'])
    assert len(names)==19
    with ThreadPoolExecutor(5) as pool:
        report=dict(pool.map(manifest_one,names))
    Path('native/basepins.py').write_text('REVISIONS='+json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
