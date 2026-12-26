"""An offline, reproducible single-file version. Verify the archive without extraction."""
from pathlib import Path
import zipfile,hashlib,time,sys,json
C=Path(__file__).parent.resolve()
html=Path('cache/weight/OneWeight.html')
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('OneWeight.zip')
files=[(html,'OneWeight.html'),(C/'README.md','README.md'),(C/'APACHE-2.0.txt','APACHE-2.0.txt')]
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for k,n in files:
        p=zipfile.ZipInfo(n,date_time=(2026,12,26,0,0,0))
        p.compress_type=zipfile.ZIP_DEFLATED;p.external_attr=0o644<<16
        z.writestr(p,k.read_bytes(),compresslevel=2)
with zipfile.ZipFile(out) as z:
    assert z.namelist()==[n for f,n in files]
    for f,n in files:
        with f.open('rb') as a,z.open(n) as b:
            x=hashlib.file_digest(a,'sha256').hexdigest()
            assert x==hashlib.file_digest(b,'sha256').hexdigest()
            print(n,f.stat().st_size,x)
with out.open('rb') as f:print(out.name,out.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest())
