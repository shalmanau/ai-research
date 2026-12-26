"""Unpack the lab's own stage archives, rejecting path changes, links, unexpected file types or replacement."""
import hashlib,sys,stat,os,re,json,zipfile,shutil,tempfile
from pathlib import Path,PurePosixPath
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unpack(p):
    home=p.parent.resolve()
    target=home/p.stem
    assert not p.is_symlink() and not target.is_symlink() and re.fullmatch('[a-zA-Z0-9._-]+',p.stem) and p.stem not in ('.','..')
    files=[]
    with zipfile.ZipFile(p) as inp:
        seen=set();sizes=0
        for item in inp.infolist():
            assert not stat.S_ISLNK(item.external_attr>>16)
            name=item.filename
            assert re.fullmatch(r'[a-zA-Z0-9_.@+=-]+(?:/[a-zA-Z0-9_.@+=-]+)*/?',name),repr(name)
            assert all(key not in ('.','..') for key in name.rstrip('/').split('/'))
            dst=target/PurePosixPath(name)
            assert not dst.is_symlink() and dst.resolve().is_relative_to(target)
            if item.is_dir():continue
            assert dst.suffix in ('.txt','.json','.npz','.csv','.npy','.pt','.jsonl','.gz','.f32','.sha256'),str(dst)
            assert dst not in seen;seen.add(dst)
            sizes+=0 if dst.exists() else item.file_size
            files.append((dst,item,name))
        assert files and sizes<shutil.disk_usage(home).free-125*2**20,(p,sizes)
        result=[]
        for dst,item,key in files:
            dst.parent.mkdir(exist_ok=True,parents=True)
            with inp.open(item) as f,tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as out:
                shutil.copyfileobj(f,out,length=2**20)
                tmp=Path(out.name)
            fingerprint=digest(tmp)
            assert tmp.stat().st_size==item.file_size
            if dst.exists():
                assert dst.is_file() and digest(dst)==fingerprint,dst
                tmp.unlink()
            else:tmp.rename(dst)
            result.append(dict(name=key,bytes=item.file_size,sha256=fingerprint))
        return dict(zip=p.name,sha256=digest(p),files=result)
def collect(folder):
    home=Path(folder)
    archives=sorted(home.glob('*.zip'));assert archives and home!=Path('.')
    rows=[]
    for p in archives:
        res=unpack(p);rows.append(res)
        print(p.name,len(res['files']),sum(q['bytes'] for q in res['files']),flush=True)
    (home/'bundles.json').write_text(json.dumps(rows,indent=2)+'\n')
    errors=list(home.rglob('*error*.txt'))
    for p in errors:print('failed stage',p)
    return int(bool(errors))
if __name__=='__main__':raise SystemExit(collect(sys.argv[1]))
