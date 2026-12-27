"""Independent transfer to QNLI-ELECTRA, using the D2 preprocessing and pinned sources."""
from pathlib import Path
import sys,os,time,json,gc
from intsafe import runner,micro,fused
from intsafe.runner import np
def transfer(name='qnli_electra',limit=None):
    from factcheck import multi_worker_template as sample
    from factcheck.cpu_probe import digest,checksum
    sample.digest=digest;sample.checksum=checksum
    path=Path(__file__).resolve().parents[1]/'factcheck'/'multi_files.json'
    data=json.loads(path.read_text())
    model=data['models'][name]
    task=data['tasks'][model['task']].copy()
    if limit is not None:task['limit']=limit
    rows,info=sample.prep(model,task)
    blob=sample.fetch(model['files']['s8'])
    session=fused.open_session(blob)
    names={q.name:{'tensor(int32)':np.int32,'tensor(int64)':np.int64}[q.type] for q in session.get_inputs()}
    assert set(names).issubset({'input_ids','attention_mask','token_type_ids'})
    return blob,info,[t[0] for t in rows],[sample.feed(rows[i:i+8],model['pad'],names) for i in range(0,len(rows),8)]
def main(out,smoke=False):
    st=time.time()
    out=Path(out).resolve()
    out.mkdir(exist_ok=True,parents=True)
    lib=fused.build(out.parent/'cg-include' if smoke else Path.cwd()/'includes')
    print('library built',round(time.time()-st,3),runner.cpu_meta(),flush=True)
    fused.test(lib)
    modes=['ordinary','flag','widen','direct','safe','reflect','shift']
    src=runner.dataset()
    if smoke:src=src[0],src[1],src[2][:6],src[3][:1]
    micro.micro(src[0],lib,out/'cj-micro.json.gz',**(dict(ms=(1,16),reps=2,quick=True) if smoke else {}))
    runner.evaluate(out/'cj-rte.json.gz',lib,src,1 if smoke else 4,modes)
    del src;gc.collect()
    print('rte elapsed s',time.time()-st,flush=True)
    test=transfer(limit=8 if smoke else None)
    print('qnli data',len(test[2]),len(test[3]),time.time()-st,flush=True)
    runner.evaluate(out/'cj-qnli.json.gz',lib,test,1 if smoke else 2,modes,tag='qnli',seed=891535)
    print('total s',time.time()-st,flush=True)
if __name__=='__main__':main(sys.argv[1],len(sys.argv)>2)
