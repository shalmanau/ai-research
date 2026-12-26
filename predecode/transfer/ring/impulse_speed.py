"""Small shape benchmark, no trained weights or candidate values involved."""
from impulse_model import *
t.manual_seed(711936)
t.set_num_interop_threads(1)
def timer(f):
    tic=time.perf_counter();q=f();return q,time.perf_counter()-tic
for A,B,C,D,O in ((13,172,9,1536,16384),(4,48,48,1536,5376),(4,48,48,5376,1536)):
 x=t.randn(A,B,D)[:,:C];w=t.randn(O,D)*.025
 print('shape',x.shape,w.shape,'stride',x.stride(),flush=True)
 f1=lambda:F.linear(x,w)
 f2=lambda:F.linear(x.contiguous().view(-1,D),w).view(A,C,O)
 f3=lambda:t.from_numpy(x.contiguous().view(-1,D).numpy()@w.numpy().T).view(A,C,O)
 f4=lambda:F.linear(x.contiguous(),w)
 ref=f2()
 for name,f in zip(('direct','flat','numpy','contiguous'),(f1,f2,f3,f4)):
    q,duration=timer(f)
    print(name,'sec',round(duration,4),'max',float((q-ref).abs().max()),'rel',float((q-ref).norm()/ref.norm()),
          'top1',int((q.argmax(-1)!=ref.argmax(-1)).sum()),flush=True)
