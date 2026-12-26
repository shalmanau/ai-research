"""Balanced real-callback replication. All unforced outputs count, including departures from the pattern."""
from guard.hardware import *
from itertools import permutations
import gc,platform

def digits_list(n=12):
    seq=[''.join(x) for x in permutations('0123456789',3) if ''.join(x) not in ('714','012','385','842')]
    rng=random.Random(277192)
    return ['714']+rng.sample(seq,n-1)
def stream(tier='cpu'):
    for condition in ('shift','shuffle','boundary','clean','replace'):
        yield (10,12,16,'714',condition,'timing' if condition=='shift' else 'control')
    for w in [4,6,8,12,16,24,32]:
        yield (w,12,16,'714','shift','scale')
    if tier=='cpu':
        for s in digits_list()[1:]:yield (10,12,16,s,'shift','timing')
        for s in ['842','385']:
            for c in ('shuffle','boundary','clean'):yield (10,12,16,s,c,'control')
        for w in [48,64]:yield (w,8,16,'714','shift','longer')
    if tier=='gpu':
        for s in digits_list(6)[1:]:yield (10,12,16,s,'shift','timing')
        for w in [48,64]:yield (w,8,16,'714','shift','longer')

def main(tag,folder='results',device='cpu',seconds=6550,threads=2,variant='cpu'):
    start=time.monotonic();root=Path(folder)
    model,tok=load(tag,threads,device,'float16' if device=='cuda' else 'float32')
    import transformers,tokenizers
    outname=f'cb-{variant}-{tag}'
    meta=dict(tag=tag,digits=digits_list(),name=MODELS[tag],variant=variant,device=device,
       platform=platform.platform(),cpu=platform.processor(),gpu=t.cuda.get_device_name(0) if device=='cuda' else '',
       torch=str(t.__version__),numpy=str(np.__version__),tokens=tokenizers.__version__,transformers=transformers.__version__,
       threads=threads,seconds=seconds,planned=len(list(stream(variant))))
    # One different request touches all paths before any timed comparisons. No generation after its end is forced.
    arms=['base','guard','wide','long','serial']
    sanity=test(model,tok,6,2,6,'385','shuffle',arms,verbose=False)
    meta['warm']=[(x['arm'],x['tokens'],x['calls'],x['same']) for x in sanity]
    print('warm',tag,meta['warm'],round(time.monotonic()-start,2),flush=True)
    data=[];trial=0
    rng=random.Random(114230+ord(tag[0]))
    balanced=arms[:];rng.shuffle(balanced);i=0
    for w,rows,a,d,case,kind in stream(variant):
        if kind=='timing':
            order=balanced[i%5:]+balanced[:i%5]
            if (i//5)%2:order=order[::-1]
            i+=1
        else:
            order=['base','guard','wide','long']
            if w<=16:order.append('serial')
            rng.shuffle(order)
        t0=time.monotonic();trial+=1
        out=test(model,tok,w,rows,a,d,case,order,trial,False)
        for x in out:x.update(tag=tag,group=kind)
        data+=out
        dump(root/(outname+'.csv'),data)
        dt=time.monotonic()-t0;total=time.monotonic()-start
        meta.update(finished=trial,complete=trial==meta['planned'],elapsed=total)
        (root/(outname+'.json')).write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
        print('CB',tag,trial,kind,w,d,case,[(z['arm'],z['calls'],z['matching'],round(z['seconds'],2)) for z in out],
              'elapsed',round(total,1),flush=True)
        if trial>=5 and total+max(2.*dt,2.1*total/trial)>seconds:break
    del model,tok
    gc.collect()
    if device=='cuda':t.cuda.empty_cache()
    print('done',tag,trial,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
