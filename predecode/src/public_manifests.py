"""Expand only explicitly enumerated experiments and verify every byte at source.
Never publish raw corpora or caches. The DH review folder is separately allowlisted.
"""
from pathlib import Path
import hashlib,csv
def verified(base,path,expected=None,size=None):
    f=base/path
    assert path and path==str(Path(path)) and not Path(path).is_absolute()
    assert '..' not in Path(path).parts and not any(c in path for c in '*?[]\0\n\t\\')
    assert all(c not in ('cache','.git','__pycache__') for c in Path(path).parts)
    assert f.is_file() and f.resolve()==f.absolute() and base.resolve() in f.resolve().parents
    if size is not None:assert f.stat().st_size==int(size),path
    if expected is not None:assert hashlib.sha256(f.read_bytes()).hexdigest()==expected,(f,expected)
    return f
def release_files(root):
    for sub,file in [('factcheck','PUBLIC.sha256'),('indexbridge','AGGREGATE.sha256sum'),('learnsource','release-list.tsv'),('factcheck/cache/dh_review','DH_REVIEW.sha256')]:
        d=root/sub
        manifest=verified(d,file)
        yield str(manifest.relative_to(root))
        with manifest.open() as f:
            if sub=='learnsource':
                approved=('tables','checks','coefficients')
                rows=[(r['sha256'],r['path'],r['bytes']) for r in csv.DictReader(f,delimiter='\t') if r['group'] in approved]
            else:rows=[(*s.strip().split(maxsplit=1),None) for s in f if s.strip()]
        for h,name,size in rows:
            if sub=='factcheck/cache/dh_review':assert name in ('proof_dh.py','quick_dh.py','review_ru.md','proof_with_full.txt','quick.txt')
            u=verified(d,name,h,size)
            yield str(u.relative_to(root))
    for pat in ('*.py','*.md','*.sh','*/*.py','*/*.md','*/*.sh'):
        for f in (root/'learnsource').glob(pat):
            if 'cache' in f.parts:continue
            yield str(verified(root,str(f.relative_to(root))).relative_to(root))
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    out=list(dict.fromkeys(release_files(root)))
    print('components',len(out),'bytes',sum((root/n).stat().st_size for n in out))
