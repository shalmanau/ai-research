#!/usr/bin/env python3
"""Offline verification from any directory. No model or network needed.
python report/recheck.py          # file checks, claims and both interval certificates
python report/recheck.py --full   # also regenerate analysis tables in a scratch directory
"""
from pathlib import Path
import csv,sys,hashlib,math,json,os,tempfile,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def single(rows,**k):
    out=[r for r in rows if all(r[a]==str(b) for a,b in k.items())]
    assert len(out)==1,(k,len(out))
    return out[0]
def require(row,**criteria):
    for k,v in criteria.items():assert row[k]==str(v),(k,row[k],v)
def check(path):
    def get(f,**keys):
        with (path/(f+'.csv')).open(encoding='utf-8',newline='') as fp:return single(list(csv.DictReader(fp)),**keys)
    for f,n,changed in [('dblocal/db-smol',89,20),('dbverify/db-smol',90,26),('dbverify/db-qwen',84,18)]:
        require(get('decoder-audit',arm='base',file=f+'.json.gz'),eligible=n,changed=changed)
    for f,n,local in [('dclocal/dc-smol',49,9),('dbverify/dc-smol',46,10),('dbverify/dc-qwen',50,23)]:
        for a,count in [('base',n),('local',local),('aligned',0)]:
            row=get('dc-summary',arm=a,file=f+'.json.gz')
            require(row,n=96,reject=count)
            if a=='aligned':require(row,kv_changed=0,logit_changed=0)
    for name,i,t,count,num in [('smol',674,.5,3,1139441075860),('smol',2569,1.,16,1024990571852),('qwen',1882,1.,16,1009076594511)]:
        require(get('dg-certificates',model=name,document=i,terms=count,temperature=t),trillionths=num)
    require(get('df-summary',domain='all',arm='base'),n=3072,outside=646,flips=200)
    require(get('df-summary',domain='all',arm='aligned'),total_logits=150994944,logit_changed=0,cache_mismatch=0,outside=0)
    require(get('dh-summary',arm='base'),n=96,tv_above=92)
    require(get('dh-forced-summary',arm='base'),forced_over_1=38)
    require(get('di-forced-summary',arm='all',T=1.),n=192,exact=1536,forced_over_1=47,forced_max_doc=3928)
    require(get('dj-summary',arm='base',domain='all'),visible=36,n=96)
    require(get('dj-summary',arm='aligned',domain='all'),visible=0,logits=0,kv=0,calls=879)
    require(get('dk-summary',arm='base'),visible=11,n=36)
    require(get('dk-summary',arm='aligned'),visible=0,logits=0,kv=0,calls=442)
    for tag,n,j in [('smol',128,119),('qwen',64,54)]:
        require(get('dl-summary',tag=tag,arm='base2',ref='base'),n=n,visible=j)
        for k,r in [('fixed2','fixed'),('fixed','serial'),('fixed2','serial')]:
            require(get('dl-summary',tag=tag,arm=k,ref=r),n=n,visible=0,logits=0,kv=0)
    if (path/'dm-summary.csv').exists():
        for k,r,count in [('base2','base',62),('head2','head',62),('local2','local',0),('fixed2','fixed',0)]:
            require(get('dm-summary',arm=k,ref=r),visible=count)
        require(get('dm-summary',arm='local',ref='serial'),visible=0,logits=960,kv=0)
        require(get('dm-summary',arm='fixed',ref='serial'),visible=0,logits=0,kv=0)
    if (path/'dn-summary.csv').exists():
        require(get('dn-summary',arm='base',ref='serial'),visible=64,n=64)
        require(get('dn-summary',arm='local',ref='serial'),visible=0,logits=1984,kv=0)
        require(get('dn-summary',arm='fixed',ref='serial'),visible=0,logits=0,kv=0)
        require(get('dn-summary',arm='local2',ref='local'),visible=0,logits=0,kv=0)
        assert abs(float(get('dn-summary',arm='local',ref='serial')['all_ratio'])-3.4384)<0.0001
    print('Core outcome checks passed:',path.name,flush=True)
def verify_tables(old,new):
    total=0;files=0
    for p in sorted(new.glob('*.csv')):
        other=old/p.name
        def read(f):
            with f.open(newline='',encoding='utf-8') as fp:
                c=csv.DictReader(fp)
                return sorted(tuple((k,r[k]) for k in sorted(r)) for r in c)
        left=read(p);right=read(other)
        assert len(left)==len(right),(p,len(left),len(right))
        for i,(l,r) in enumerate(zip(left,right)):
            assert len(l)==len(r)
            for (name,v),(nm,w) in zip(l,r):
                assert name==nm
                if v!=w:
                    try:
                        assert (len(v)<24 and len(w)<24 and math.isclose(float(v),float(w),rel_tol=1e-10,abs_tol=1e-12)),(p.name,i,name,v,w)
                    except (TypeError,ValueError):raise AssertionError((p.name,i,name,str(v)[:70],str(w)[:70]))
                total+=1
        files+=1
    print('Recomputed',files,'tables,',total,'fields match',flush=True)
    assert files>=25
def recalculate():
    names=['consistency_eval','transfer_eval','probability_eval','normalization','sampling_eval','forced_eval','live_eval','edit_eval','batch_eval']
    if (ROOT/'results/dm-summary.csv').exists():names.append('factor_eval')
    if (ROOT/'results/dn-summary.csv').exists():names.append('confirm_eval')
    with tempfile.TemporaryDirectory(prefix='int8-replay-') as tmp:
        folder=Path(tmp);(folder/'results').mkdir();(folder/'data').mkdir()
        for group in ('czlocal','czmain','dalocal','dblocal','dbverify','dclocal','ddlocal','delocal','dflocal','dglocal','dhlocal','dilocal','djlocal','dklocal','dllocal','dmlocal','dnlocal'):
            fs=ROOT/'data'/group
            for src in [*fs.glob('*.json.gz'),*fs.glob('di-evidence-*.npz')]:
                if not src.name.startswith(tuple(['cz-']+['d'+c+'-' for c in 'abcdefghijklmn'])):continue
                if '-pilot' in src.name or '-dev' in src.name:continue
                target=folder/'data'/group/src.name
                target.parent.mkdir(exist_ok=True)
                try:os.link(src,target)
                except OSError:shutil.copyfile(src,target)
        env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMP_NUM_THREADS='1')
        for script in names:
            print('Replaying',script,flush=True)
            out=subprocess.run([sys.executable,'-B','-m','intsafe.'+script],cwd=folder,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if out.returncode:
                print(out.stdout[-3000:]);out.check_returncode()
        check(folder/'results')
        verify_tables(ROOT/'results',folder/'results')
def main():
    if not __debug__:raise SystemExit('Run without -O')
    index=ROOT/'SHA256SUMS'
    if index.exists():
        files=index.read_text(encoding='utf-8').splitlines()
        for x in files:
            digest,name=x.split('  ',1)
            p=ROOT/name
            assert ROOT in p.resolve().parents and sha(p)==digest,name
        print(len(files),'checksums verified',flush=True)
    check(ROOT/'results')
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('certificate',ROOT/'report/prove.py');proof=module_from_spec(spec);spec.loader.exec_module(proof)
    expected=json.loads((ROOT/'results/di-certified.json').read_text())
    for name in ('three','full'):
        assert proof.certify(ROOT/('data/dilocal/di-evidence-'+name+'.npz'))==expected[name]
    if '--full' in sys.argv:recalculate()
    print('OK',flush=True)
if __name__=='__main__':main()
