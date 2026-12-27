"""Static origins in three pinned graphs. Reads only constants and graph syntax.
Outside the ONNX shape rules, unsupported topologies fail closed.
Use one process, one thread and an unoptimized Python interpreter.
"""
from pathlib import Path
import sys,json,time,gzip,resource,gc
sys.dont_write_bytecode=True
import review_dependency as dep

DATA=Path('../data')
CASES={
    'medium':(2,'dhlocal/dh-medium.json.gz','67f94f641a039533e846f1c429d21be46a9601bc458109db1d1a5e7e5f310c9f'),
    'qwen':(8,'dbverify/dc-qwen.json.gz','075bffe8ffbc55d68620fa65a4d2aad43d65d68a41622f4953c13437ef07c0e9'),
    'smol':(2,'ddlocal/dd-smol.json.gz','425c0094f7be775e8ef7a372eefa259b0b117b25ab74b2d9894390c45b4880ee'),
}


def anchor(tag):
    n,path,expected=CASES[tag]
    data=json.loads(gzip.decompress((DATA/path).read_bytes()))
    assert data['complete'] and len(data['runs'])==data['count']
    assert data['tag']==tag and data['model']==dep.META[tag]
    setup=data['setup'] if tag!='medium' else dict(**data['transform'],**data['attention'],g_hash=data['aligned'])
    assert setup['window']==n and setup['heads']==1 and setup['g_hash']==expected
    assert data.get('precise',data.get('flag'))
    return data,setup


def check(tag,all_lengths):
    n,path,expected=CASES[tag]
    if '--standalone' in sys.argv:
        prior=json.loads(Path('review_dependency_'+tag+'.json').read_text())
        data=dict(threads=prior['inference_threads'],version=prior['inference_version'])
        setup=None
        history=prior['observed_histories']
    else:
        data,setup=anchor(tag)
        history=sorted({r['length']-1 for r in data['runs']}) if tag=='smol' else [32]
    limit={'smol':(1,223),'medium':(16,335),'qwen':(32,32)}[tag]
    assert set(history)<=set(range(limit[0],limit[1]+1))
    with dep.source(tag) as (blob,fingerprint):
        local,m=dep.rewrite_window(blob,n)
        if setup is not None:
            for k in ('matmuls','quantizers','local','window','matrix_shapes'):assert m[k]==setup[k]
        tested,meta=dep.ragged(local,n,True,True)
        if setup is not None:
            for k,v in meta.items():assert setup[k]==v
        sig=fingerprint(tested)
        assert sig==expected
        print(tag,sig,'verified',flush=True)
        neg,meta=dep.rewrite_window(blob,n,scope=set(range(m['quantizers']-1)))
        shared,_=dep.ragged(neg,n,True,True)
        shared_hash=fingerprint(shared)
    rec=dict(vocab=json.loads((dep.CACHE/(tag+'-config.json')).read_text())['vocab_size'],width=n,source=path,
             inference_threads=data['threads'],inference_version=data['version'],
             observed_histories=history,anchor_history=history[0],checks={})
    for label,model,digest in [('aligned',tested,sig),('base',blob,dep.META[tag]['files']['onnx/model_int8.onnx'][2]),
                             ('one_shared',shared,shared_hash)]:
        row=dep.audit(label,model,digest,tag,n,history[0])
        print(tag,label,row,flush=True)
        if label=='aligned':
            assert row['possible_logit_edges']==row['possible_kv_edges']==0
            assert row['logit_mask']==[(1<<(j+1))-1 for j in range(n)]
        else:
            assert row['possible_logit_edges']==n*(n-1)//2
            if label=='one_shared':assert row['possible_kv_edges']==0
            else:assert row['possible_kv_edges']>0
        rec['checks'][label]=row
    lengths=list(range(limit[0],limit[1]+1)) if all_lengths else [history[0]]
    for k,H in enumerate(lengths):
        if H==history[0]:continue
        row=dep.audit('aligned',tested,sig,tag,n,H)
        assert row==rec['checks']['aligned'],(tag,H,row)
        if (k+1)%24==0:print(tag,'history',H,'ok',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    rec['lengths']=[lengths[0],lengths[-1],len(lengths)]
    if '--standalone' in sys.argv:
        assert rec['checks']==prior['checks']
        if all_lengths:assert rec==prior
    return rec


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    quick='--quick' in sys.argv
    info={}
    for tag in [v for v in sys.argv[1:] if v in CASES] or list(CASES):
        t=time.process_time()
        info[tag]=check(tag,not quick)
        gc.collect()
        print(tag,'done',time.process_time()-t,'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        if not quick and '--standalone' not in sys.argv:Path('review_dependency_'+tag+'.json').write_text(json.dumps(info[tag],indent=2,sort_keys=True)+'\n')
