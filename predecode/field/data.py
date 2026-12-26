"""Public UCI REALDISP without releasing participant-level raw data."""
from pathlib import Path
import numpy as np,zipfile,requests,io,os,hashlib,time,sys,json
root=Path('cache/field')
url='https://archive.ics.uci.edu/static/public/305/realdisp+activity+recognition+dataset.zip'
def source():
    root.mkdir(exist_ok=True,parents=True)
    p=root/'realdisp.zip'
    if not p.exists():
        tmp=root/('rd.'+str(os.getpid()))
        for i in range(3):
            try:
                with requests.get(url,timeout=240,stream=True) as resp:
                    print(resp.status_code,resp.headers.get('Content-Length'),flush=True)
                    resp.raise_for_status()
                    with tmp.open('wb') as f:
                        for k,chunk in enumerate(resp.iter_content(2**20)):
                            f.write(chunk)
                            if k%100==99:print(k+1,'MB',flush=True)
                assert zipfile.is_zipfile(tmp)
                tmp.replace(p);break
            except Exception:
                if i==2:raise
                time.sleep(2**i)
    return p
if __name__=='__main__':
    p=source()
    with p.open('rb') as f:print('total',p.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest())
    z=zipfile.ZipFile(p)
    print([(a.filename,a.file_size) for a in z.infolist()][:9],len(z.infolist()))
