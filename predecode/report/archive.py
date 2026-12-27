#!/usr/bin/env python3
"""Build a narrow, deterministic offline kit from the checked publisher tree.
All data paths are explicit. Never add caches, model weights, raw corpora or credentials.
"""
from pathlib import Path
import re,sys,hashlib,zipfile,io,json,gzip
def digest(b):return hashlib.sha256(b).hexdigest()
def members(root):
    explicit=[
        'report/Apache-2.0.txt','report/graphs.py','report/make_patches.py','report/patch.template',
        'logs/patch-check','logs/patch-build','logs/patch-public','report/START.md','report/research.pdf','report/lab.html','report/peers.py','report/ghost.py',
        'report/recheck.py','report/prove.py','report/archive.py','report/abstract.md',
        'report/peers.json','report/branches.json','report/decoder_words.json',
        'factcheck/cpu_probe.py','factcheck/NOTICE.txt','guard/edit_inputs.py',
        'guard/minimax.md','guard/sharp.md','guard/proof.md','guard/replication.md','guard/cliff.py','guard/hf_guard.py',
        'native/axis_bench.py','native/mean-ouro.bf16','native/mean-muon.bf16',
        'reports/native/axis/ouro-candidate.npz','reports/native/axis/muon-candidate.npz',
        'results/di-certified.json','data/dilocal/di-evidence-full.npz','data/dilocal/di-evidence-three.npz',
        'factcheck/cache/dh_review/DH_REVIEW.sha256','factcheck/cache/dh_review/proof_dh.py','factcheck/cache/dh_review/quick_dh.py',
        'factcheck/cache/dh_review/proof_with_full.txt','factcheck/cache/dh_review/quick.txt','factcheck/cache/dh_review/review_ru.md',
        'results/bp-ouro-tasks.csv','results/bp-muon-tasks.csv','results/bq-ouro-tests.csv',
        'results/cf-xeon.csv','results/ce-main.csv','results/cb-audit.csv','records/links.md','records/results.md',
        'logs/dg-identity','logs/dh-tests','logs/peers-live','logs/peers-qwen','logs/peers-fast','logs/ghost-live','logs/ghost-mass',
        'logs/dj-check','logs/dk-check','logs/dl-check','logs/dm-check','logs/dn-check','logs/lab-test',
        'logs/di-check','logs/di-full','logs/df-check','logs/dg-both','logs/dh-check','logs/dc-audit']
    for i in [67,68,69,81,85,90,*range(105,120)]:explicit.append('experiments/'+str(i)+'.md')
    for f in explicit:
        assert (root/f).is_file(),f
        yield f
    for pattern in ('intsafe/*.py','intsafe/*.cpp','intsafe/*.md','intsafe/requirements.txt','intsafe/decoder_files.json',
                    'indexbridge/review_*.md','indexbridge/review_*.json','indexbridge/review_*.py',
                    'results/decoder-*.csv','results/d[a-n]-*.csv'):
        for p in root.glob(pattern):yield str(p.relative_to(root))
    for group in ('czlocal','czmain','dbverify',*['d'+j+'local' for j in 'abcdefghijklmn']):
        names=[z[:2] for z in ('cz','db','dc')] if group=='dbverify' else [group[:2]]
        for k in names:
            files=[p for p in (root/'data'/group).glob(k+'-*.json.gz') if '-pilot' not in p.name and '-dev' not in p.name]
            assert files,(group,k)
            for p in files:yield str(p.relative_to(root))
def build(root,target):
    root=root.resolve();names=sorted(set(members(root)))
    def reject(s):
        if re.search(rb'KGAT_[a-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{12,}|hf_[A-Za-z0-9]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY',s):
            raise ValueError('credential-like content')
    def put(z,n,b):
        nonlocal raw
        raw+=len(b)
        it=zipfile.ZipInfo('predecode/'+n,date_time=(2026,12,27,0,0,0))
        it.create_system=3;it.external_attr=0o100644<<16
        z.writestr(it,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    sums={};raw=0
    target.parent.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(target,'w') as z:
        for name in names:
            p=root/name
            assert root in p.resolve().parents and p.resolve()==p and not p.is_symlink() and '..' not in p.parts
            assert not ({'.git','__pycache__','access.md','instructions.md'}&set(p.parts))
            if 'cache' in p.parts:assert name.startswith('factcheck/cache/dh_review/')
            b=p.read_bytes()
            if name.endswith('.json.gz'):
                content=gzip.decompress(b);reject(content)
                assert json.loads(content)['complete']
            elif name.endswith('.npz'):
                with zipfile.ZipFile(io.BytesIO(b)) as t:
                    for m in t.namelist():
                        assert m.endswith('.npy') and '/' not in m
                        reject(t.read(m))
            else:reject(b)
            sums[name]=digest(b)
            put(z,name,b)
        put(z,'SHA256SUMS',''.join(v+'  '+k+'\n' for k,v in sums.items()).encode())
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist())==len(sums)+1
        for n,v in sums.items():assert digest(z.read('predecode/'+n))==v
    print(len(names),'files checked by content digest',raw,'uncompressed bytes')
    print(target,target.stat().st_size,digest(target.read_bytes()))
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    build(root,Path(sys.argv[1] if len(sys.argv)>1 else 'Research.zip'))
