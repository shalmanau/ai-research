"""Cross-model fixture with separate discovery and test forward passes. Resumable by stage."""
from batch import *
import traceback,gc
import concurrent.futures as cf
def run(dest):
    dest=Path(dest).absolute()
    reader.dtype=t.float32;t.set_num_threads(2)
    t.backends.cuda.matmul.allow_tf32=False
    ng=t.cuda.device_count()
    print('runtime', t.__version__,ng,np.__version__,flush=True)
    import runs.ring as rg
    for k in ('train','test','news'):rg.get(k)
    for k in ('sber','x-ru'):reader.sample(k,1)
    def job(name,tag,d,bs,teacher=None):
        if 'cuda' in d:t.cuda.set_device(d)
        print(name,d,tag,teacher,time.strftime('%T'),flush=True)
        try:
            one(tag,dest/name,device=d,teacher=teacher,bs=bs,extra=True)
        except Exception as e:
            traceback.print_exc()
            (dest/(name+'-error.txt')).write_text(repr(e))
        gc.collect()
        if 'cuda' in d:t.cuda.empty_cache()
        print('end',name,time.strftime('%T'),flush=True)
    def first(device):
        job('qwen','q05',device,8)
        job('weights','q05',device,8,'qbase')
    def second(device):
        job('sm17','sm17',device,6)
        job('q15','q15',device,6)
    if ng>=2:
        with cf.ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(k,'cuda:'+str(i)) for i,k in enumerate([first,second])]
            for job0 in jobs:job0.result()
    else:
        device='cuda:0' if ng else 'cpu'
        first(device);second(device)
