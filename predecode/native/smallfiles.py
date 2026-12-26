"""Public GeneralFY counter-checks. Only weights_only and validated hashes for checkpoints."""
from source import *
SMALL='GeneralFY/mini-research-on-looped-transformers2026'
REV='1164805a548bb4ef9d59b148a689e7c75b0a95a2'
PREFIX=f'https://huggingface.co/{SMALL}/resolve/{REV}/'
def pin():
    import requests
    r=requests.get('https://huggingface.co/api/models/'+SMALL+'/revision/'+REV+'?blobs=true',timeout=40)
    r.raise_for_status()
    files=r.json()['siblings'];print([p['rfilename'] for p in files],flush=True)
    rep={f['rfilename']:f['lfs']['sha256'] for f in files if f['rfilename'].startswith('checkpoints/') and f['rfilename'].endswith('.pt')}
    assert len(rep)==4
    Path('native/smallpins.py').write_text('SMALL_CHECKPOINTS='+json.dumps(rep,indent=2)+'\n')
def fetch(name):
    p=download(PREFIX+name,BASE/'small'/name)
    if name.endswith('.pt'):
        from smallpins import SMALL_CHECKPOINTS
        assert sha(p)==SMALL_CHECKPOINTS[name]
    return p
if __name__=='__main__':
    pin()
    from smallpins import SMALL_CHECKPOINTS
    f=fetch('src/model.py')
    for p in SMALL_CHECKPOINTS:print(fetch(p),flush=True)
