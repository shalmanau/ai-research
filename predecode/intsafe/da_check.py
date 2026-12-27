"""Audit a block with per-token quantization plus ragged floating attention."""
from intsafe.decoder import (inputs,cpu_meta,sha,state_hash,session,blank,record,score,top,single,
                             check_two,check_eight,rewrite_window,np,rt,gzip,Path,time,json,sys,gc)
from intsafe.ragged import ragged
def go(dest,tag='smol',offset=32,n=192,head=0,root='AUTO',threads=1):
    if root=='AUTO':root=None
    offset,n,head,threads=map(int,(offset,n,head,threads))
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,4)
    def log(*a):print(tag,head,*a,clock(),flush=True)
    item,cfg,tok,items,blob=inputs(tag,offset,n,root)
    log('model')
    base=session(blob,True,threads)
    empty=blank(base,cfg)
    code,meta=rewrite_window(blob,8);del blob
    graph,detail=ragged(code,8,bool(head))
    del code
    gc.collect()
    log('build',meta['matmuls'],detail)
    test=session(graph,True,threads);digest=sha(graph);del graph;gc.collect()
    d=dict(tag=tag,cpu=cpu_meta(),version=rt.__version__,seconds=clock(),model=item,
        start=offset,count=n,flag=True,runs=[],complete=False,threads=threads,
        setup=dict(**meta,**detail,g_hash=digest))
    log('ready')
    def save():
        d['seconds']=clock()
        tmp=dest.with_suffix('.partial')
        b=json.dumps(d,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
        tmp.write_bytes(gzip.compress(b,mtime=0));tmp.replace(dest)
    for num,(i,ids) in enumerate(items):
        C,y,refs,rec=single(base,empty,ids)
        rec.update(document=i,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()))
        rec['ragged']=check_eight(test,C,y,refs,ids)
        assert state_hash(C)==rec['digest']
        d['runs'].append(rec)
        if num<3 or not (num+1)%16:
            log('row',num+1,'ideal reject',
                 sum([v['token'] for v in q['ragged']['oracle']][:7]!=[v['token'] for v in q['serial']][:7] for q in d['runs']),
                 'drift',sum(v['linf']>.001 for q in d['runs'] for v in q['ragged']['oracle']))
            save()
    d['complete']=True;save();log('done')
if __name__=='__main__':go(*sys.argv[1:])
