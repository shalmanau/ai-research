"""Memory-bounded execution of the same CZ test; one active runtime session.
Intermediate per-document state stays in a disposable local cache. Test equality
again when re-opening it. Times here are grouped, never interleaved by arm.
"""
from intsafe.decoder import (inputs,cpu_meta,sha,state_hash,session,blank,record,score,top,single,
                             check_two,check_eight,rewrite_window,np,rt,gzip,Path,time,json,sys,gc)
def write(dest,d):
    tmp=dest.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(dest)
def trim():
    import ctypes
    gc.collect()
    try:ctypes.CDLL(None).malloc_trim(0)
    except Exception:pass
def run(dest,tag,stage,offset=32,n=192,root='cache/cq',scratch='/dev/shm/cz-checkpoints'):
    offset,n=int(offset),int(n)
    tic=time.monotonic();dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    path=Path(scratch)/(tag+'-'+str(offset))
    path.mkdir(exist_ok=True,parents=True,mode=0o700)
    def clock():return round(time.monotonic()-tic,4)
    def log(*a):print(tag,stage,*a,clock(),flush=True)
    item,cfg,tok,items,blob=inputs(tag,offset,n,root)
    log('model',len(blob),'n',n)
    if dest.exists():
        d=json.loads(gzip.decompress(dest.read_bytes()))
        assert d['model']==item and d['tag']==tag and d['version']==rt.__version__
        assert offset==d['start'] and n==d['count']
    else:
        assert stage=='base'
        additional=set(tok.get_added_tokens_decoder().keys())
        stop=cfg.get('eos_token_id',[])
        additional.update(stop if isinstance(stop,list) else [stop])
        d=dict(tag=tag,cpu=cpu_meta(),version=rt.__version__,seconds=clock(),model=item,
            start=offset,count=n,flag=True,runs=[],pilots=[],checks=[],complete=False,threads=1,
            setup={},stages={},special=sorted(t for t in additional if t is not None))
    if stage not in ('base','repeat','common','two','eight'):raise KeyError(stage)
    if stage in ('two','eight','common'):
        assert len(d['runs'])==n
        k={'two':2,'eight':8,'common':0}[stage]
        code,meta=rewrite_window(blob,k or 8,k>0)
        del blob;trim()
        d['setup'][str(k)]=dict(**meta,hash=sha(code),seconds=clock())
        log('rewritten',meta)
    else:code=blob;del blob
    sess=session(code,True,1);del code;trim()
    empty=blank(sess,cfg)
    log('session started')
    before=d['stages'].get(stage,0)
    def save():
        d['stages'][stage]=before+clock()
        d['seconds']=sum(d['stages'].values())
        write(dest,d)
    counts=[0,0]
    for num,(i,ids) in enumerate(items):
        state=path/(str(i)+'.npz')
        if stage=='base':
            if num<len(d['runs']):continue
            C,y,refs,rec=single(sess,empty,ids)
            opt=top(refs[0]);assert opt[0]==y[1]
            rec.update(document=i,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()),arms={},
                       candidates=opt,names=[tok.decode([j],skip_special_tokens=False) for j in opt])
            rec['arms']['base']=dict(two=check_two(sess,C,y[0],refs[0],opt,repeat=num<2),
                                  eight=check_eight(sess,C,y,refs,ids))
            assert state_hash(C)==rec['digest']
            np.savez(state,refs=np.asarray(refs),**C)
            d['runs'].append(rec)
        elif stage=='repeat':
            r=d['runs'][num]
            seen=r['arms']['base']['two']
            if len(seen['fixed'])>=2 and counts[0]<12:counts[0]+=1
            elif seen['cycles'] and counts[1]<12:counts[1]+=1
            else:continue
            if any(row['row']==num for row in d['checks']):continue
            C,y,refs,fresh=single(sess,empty,ids)
            same_r=fresh['digest']==r['digest'] and fresh['serial']==r['serial'] and y[0]==r['a']
            t=check_two(sess,C,y[0],refs[0],r['candidates'][::-1],True)
            d['checks'].append(dict(row=num,document=i,serial=same_r,match=t['outputs'][::-1]==seen['outputs'],data=t))
            log('repeat',num,same_r,t['outputs'][::-1]==seen['outputs'])
        else:
            if stage=='common' and num>=32:break
            r=d['runs'][num]
            control=r['arms'].setdefault('common' if stage=='common' else 'local',{})
            if stage in control or (stage=='common' and len(control)==2):continue
            assert i==r['document'] and r['ids_digest']==sha(np.asarray(ids,dtype='<i4').tobytes())
            with np.load(state,allow_pickle=False) as archive:
                C={k:archive[k] for k in archive if k!='refs'};refs=archive['refs']
            assert state_hash(C)==r['digest'] and [record(u) for u in refs]==r['serial']
            y=[r['a']]+[q['token'] for q in r['serial']]
            if stage in ('common','two'):
                control['two']=check_two(sess,C,y[0],refs[0],r['candidates'],repeat=num<2)
            if stage in ('common','eight'):
                control['eight']=check_eight(sess,C,y,refs,ids)
            assert state_hash(C)==r['digest']
        if num<3 or not (num+1)%8:
            arm='base' if stage in ('base','repeat') else 'common' if stage=='common' else 'local'
            seq=[p['arms'][arm] for p in d['runs'][:num+1]]
            log('row',num+1,'double/cycle/ideal reject',
                 sum(len(q.get('two',{}).get('fixed',[]))>1 for q in seq),
                 sum(bool(q.get('two',{}).get('cycles')) for q in seq),
                 sum([v['token'] for v in q['eight']['oracle']][:7]!=[v['token'] for v in r['serial']][:7]
                     for q,r in zip(seq,d['runs']) if 'eight' in q))
            save()
    d['finished']=sorted(set(d.get('finished',[]))|{stage})
    d['complete']=len(d['finished'])==5
    save();log('done',d['finished'])
if __name__=='__main__':run(*sys.argv[1:])
