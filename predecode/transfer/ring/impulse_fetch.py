"""Verify local public model files. Downloads require --fetch and never overwrite a file."""
import argparse,hashlib,os,sys,tempfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'native'))
from smallpins import SMALL_CHECKPOINTS

LEE_TOKEN='1fe93b6152957cf9cfd6d89002467f789ce8b3f3e000b3a2edf27c808ddd0b9e'
MODELS=[
('Mihara-bot/LoopLM-Llama3Arch-2x10-Muon','a61a18bab07d1f2fd09aa59fa76a47a17185aeb8',
 '17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0',
 '2c7ec16e010797ec48f877eb8401a06579d7810954f6c5dcd0624b1471073f66',
 '6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b'),
('ml-ryanlee/ldepth-looped-2x8-1e18-d896','68428af5d4f9011d99d7d38f289d4fc643b56847',
 'a7e31984bb9d99a804366996b24db11a29c0656b4c63e295f147ecd2feaa6fa8',
 '23e4ba6bb2e3d02b11a02862c8d6c0288958445207667e014a9dbc1436a9baeb',LEE_TOKEN),
('ml-ryanlee/ldepth-looped-4x4-1e18-d896','8850a46e5fad3e5a518390d3f400c9602cec28fb',
 '49aa1562331eeefe104c6af52d364e39a9f52715f3470151543b365f696d9a12',
 '3527267ee161bba0abf2597ac7e12f3fb87d5325b41faee85b80f98e53852c26',LEE_TOKEN)]
def files(demo=False):
    for repo,rev,weights,config,tokenizer in MODELS:
        for name,value in [('model.safetensors',weights),('config.json',config),('tokenizer.json',tokenizer)]:
            url=f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
            dest=BASE/'cache/native'/repo.split('/')[-1]/name
            yield url,dest,value
            if demo:return
    for name,value in SMALL_CHECKPOINTS.items():
        remote='GeneralFY/mini-research-on-looped-transformers2026/resolve/1164805a548bb4ef9d59b148a689e7c75b0a95a2/'+name
        yield 'https://huggingface.co/'+remote,BASE/'cache/native/small'/name,value
    url='https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet'
    yield url,BASE/'cache/w2-train.parquet','e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'

def verify(path,expected):
    with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=expected:raise ValueError(f'Checksum mismatch for {path.name}. Existing files have been left unchanged.')
def obtain(url,dest,digest):
    import requests
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        with requests.get(url,timeout=(15,300),stream=True) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_content(2**20):tmp.write(chunk)
        tmp.flush()
        verify(Path(tmp.name),digest)
        os.link(tmp.name,dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch',action='store_true',help='Fetch missing files from pinned HF revisions.')
    p.add_argument('--demo',action='store_true',help='Only check the Muon checkpoint.')
    args=p.parse_args()
    size=0
    for url,path,value in files(args.demo):
        if not path.exists():
            if not args.fetch:raise FileNotFoundError(f'{path} missing. Re-run with --fetch to download.')
            obtain(url,path,value)
        verify(path,value)
        size+=path.stat().st_size
        print('ok',path.relative_to(BASE))
    print('Total bytes',size)
