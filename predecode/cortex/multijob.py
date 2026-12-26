"""Simultaneous cross-weights and cross-architecture measurement, every test with its own immutable calibration."""
from batch import *
import concurrent.futures as cf
def run(dest):
    reader.dtype=t.float32;t.set_num_threads(2)
    t.backends.cuda.matmul.allow_tf32=False
    ng=t.cuda.device_count()
    print('runtime', t.__version__,ng,np.__version__,flush=True)
    import runs.ring as rg
    for k in ('train','test','news'):rg.get(k)
    for k in ('sber','x-ru'):reader.sample(k,1)
    def first(device):
        if 'cuda' in device:t.cuda.set_device(device)
        for teacher in [None,'qbase']:
            one('q05',dest/('weights' if teacher else 'qwen'),device=device,teacher=teacher,bs=8)
    def second(device):
        if 'cuda' in device:t.cuda.set_device(device)
        one('sm17',dest/'sm17',device=device,bs=6)
    if ng>=2:
        with cf.ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(k,'cuda:'+str(i)) for i,k in enumerate([first,second])]
            for job in jobs:job.result()
    else:
        device='cuda:0' if ng else 'cpu'
        first(device);second(device)
