"""Common time-response protocol across independent fixed-loop decoder families."""
from yfirst import *
from timegrid import *
from lee import Lee

def loopnet(tag,dev):
    if tag.startswith('lee'):return Lee(dev,tag=tag)
    if tag=='llama':return model(tag,dev)
    return BaseLoop(tag,dev)
def plan(m,light=False):
    L=m.L;start=L//2
    for amp in (.5,2.):
        yield (start,'scale',str(amp),amp,0,0)
        if not light:yield (start,'second',str(amp),amp,1,0)
    if hasattr(m,'tied') and not m.tied:return
    for delta in [1,2]:
        if delta>=m.L:continue
        yield (0,'pre',str(delta),'state',0,delta)
        if start+delta<=L and not light:
            yield (start,'future',str(delta),'state',0,start+delta)
            yield (start,'past',str(delta),'state',0,max(0,start-delta))
    if not light:
        for amp in [.25,.75,1.25,1.5]:
            yield (start,'scale',str(amp),amp,0,0)

def schedule(m,z,actions,ts,stop,bs=16):
    x=z[0];n=len(x)
    for begin in sorted(set(i[0] for i in actions)):
        todo=[i for i in actions if i[0]==begin]
        group=max(bs//n,1)
        for k in range(0,len(todo),group):
            batch=todo[k:k+group]
            h=t.cat([change(z[begin],z[donor][:,idx],op,idx) for step,lab,desc,op,idx,donor in batch])
            for i in range(begin,stop):
                h=m.step(h,None,i)
                if i+1 in ts:
                    for case,r in zip(batch,h.split(n)):
                        _,lab,desc=case[:3]
                        yield r,lab,desc,i+1,begin

@t.inference_mode()
def one(m,dest,split='validation',n=6,T=128,light=False):
    L=m.L;bound=getattr(m,'tied',True)
    stop=L+2 if bound else L
    q=ids(m,split,n,T)
    z,p=trace(m,q,8,stop)
    goal=read(m,z[L])
    rec=Recorder(m,q,goal,dest,split,time.monotonic())
    ts=list(range(max(L//2+1,L-3),stop+1))
    for k in ts:rec.add(z[k],'ref','native',k,-1)
    rec.flush()
    todo=list(plan(m,light))
    for h,lab,desc,k,i in schedule(m,z,todo,ts,stop):
        rec.add(h,lab,desc,k,i)
    rec.flush()
    return rec.rows

@t.inference_mode()
def main(dest,tags,dev='cpu',light=False,n=6,T=128):
    if 'cuda' in dev:t.cuda.set_device(dev)
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    total=[];tic=time.monotonic()
    for tag in tags:
        if tag in REVISIONS:path=BASE/REVISIONS[tag][0].split('/')[1]/REVISIONS[tag][-1]
        else:path=BASE/SOURCES[tag][0].split('/')[1]/'model.safetensors'
        new=not path.exists();m=loopnet(tag,dev)
        print('begin',tag,round(time.monotonic()-tic,3),flush=True)
        total.extend(one(m,dest/tag,n=n,T=T,light=light))
        del m;gc.collect()
        if 'cuda' in dev:t.cuda.empty_cache()
        if new and os.getenv('PURGE_TEMP')=='1':path.unlink()
        record(dest,total)
        print('finish',tag,round(time.monotonic()-tic,3),flush=True)
if __name__=='__main__':
    t.set_num_threads(1);main('reports/native/leegrid',['lee'],light=True,n=1,T=128)
