"""DN. Longer generation, wall and thread clocks per arm. See experiments/119.md."""
import random,json,time,gzip,sys
from pathlib import Path
from intsafe.batch import clients,generate,inputs,cpu_meta,sha,session,rt,write,trim
from intsafe.clients_factor import cross
class Meter:
    def __init__(self,net):self.net=net;self.cost=0.
    def __getattr__(self,key):return getattr(self.net,key)
    def run(self,*a):
        now=time.thread_time();out=self.net.run(*a);self.cost+=time.thread_time()-now
        return out
def run(dest='data/dnlocal/dn-smol.json.gz',root='cache/cq'):
    if root=='AUTO':root=None
    dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,5)
    model,cfg,tok,items,blob=inputs('smol',896,64,root)
    graphs={};nets={}
    for k in ('base','fixed','local'):
        if k=='fixed':blob,meta=clients(blob)
        if k=='local':blob=cross(blob,False)
        nets[k]=session(blob,True,1);graphs[k]=sha(blob);trim()
        print('DN graph',k,graphs[k],clock(),flush=True)
    del blob;trim()
    data=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,threads=1,precise=True,
              model=model,aligned=graphs['fixed'],transform=meta,graphs=graphs,start=896,n=64,group=8,
              tag='smol',setup=clock(),limit=32,runs=[])
    if dest.exists():
        old=json.load(gzip.open(dest))
        for k in ('cpu','version','model','aligned','limit','start','n','graphs'):assert old[k]==data[k]
        data['runs']=old['runs']
    def checkpoint():
        data['seconds']=clock();write(dest,data)
    def first(col):return [items[col*8+b] for b in range(8)]
    def latin(col):return [items[((col+b)%8)*8+b] for b in range(8)]
    modes=['serial','base','local','local2','fixed']
    for j in range(8):
        if j<len(data['runs']):continue
        order=modes.copy();random.Random(119000+j).shuffle(order)
        row=dict(plan=order,index=j,arms={});d=row['arms']
        for k in order:
            net=Meter(nets['base' if k=='serial' else k.rstrip('2')])
            now=time.perf_counter();cpu=time.thread_time()
            if k=='serial':
                r=[generate(net,cfg,tok,[x],32) for x in first(j)]
                d[k]=dict(times=[sum(z) for z in zip(*(q['times'] for q in r))],docs=[q['docs'][0] for q in r],individual=[v['times'] for v in r])
            else:d[k]=generate(net,cfg,tok,latin(j) if k.endswith('2') else first(j),32)
            d[k].update(full=time.perf_counter()-now,thread=time.thread_time()-cpu,cpu=net.cost)
        data['runs'].append(row)
        checkpoint()
        def delta(k,field):return sum(u[field]!=v[field] for u,v in zip(d[k]['docs'],d['serial']['docs']))
        print('DN',j+1,'base / local / fixed',*[tuple(delta(k,name) for name in ('visible','logits','kv')) for k in ['base','local','fixed']],
            'times S,B,L,F',*[round(sum(d[k]['times']),3) for k in ['serial','base','local','fixed']],clock(),flush=True)
    data['complete']=True;checkpoint();print('DN done',clock())
if __name__=='__main__':run(*sys.argv[1:])
