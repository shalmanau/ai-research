"""Frozen treatments prior to looking at any external language assessment scores."""
from schedule_fit import *
from scheduler_controls import taps
from infer import fromfile
from temp_control import calibrate
from assess import *
class Extras:
    def __init__(self,home,dev):
        home=Path(home)
        self.inverse=json.loads((home/'temperatures.json').read_text())
        self.rules={name:t.as_tensor(fromfile(home/(name+'.npz')),device=dev)
                  for name in ['noise24','train24','shared24','repeated24','same24']}
    def set_batch(self,batch,dev):
        self.sizes=t.as_tensor([q.prefix for q in batch],device=dev,dtype=t.long)
    def __call__(self,m,z,r,k):
        if r!=2:return
        assert k==8 and len(self.sizes)==len(z[0])
        x=z[3]*((k-3)/(m.L-3))
        for i in range(3,k):x=m.step(x,None,i)
        yield 'analytical-2',m.exit(x)
        yield 'tempraw-2',m.exit(z[k])*self.inverse['raw']
        yield 'tempradius-2',m.exit(x)*self.inverse['analytical']
        yield 'taps-2',m.exit(taps(m,z[0],k,scope='prompt',sizes=self.sizes))
        for name,table in self.rules.items():
            result=m.exit(execute(m,z[0],table))
            yield name+'-2',result
            if name=='noise24':yield 'tempnoise-2',result*self.inverse['noise24']
def create_arms(home,dev):
    home=Path(home)
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=model('llama',dev)
    with np.load(home/'noise24.npz') as fixture:
        assert np.array_equal(fixture['inputs'],synth(m,'noise',24).cpu().numpy())
    for name,source,mode in [('train24','train','separate'),('shared24','noise','shared'),('repeated24','one','separate'),
                             ('same24','noise','separate')]:
        u=synth(m,source,24)
        fit_case(m,8,u,mode=mode,cut=3,maxiter=32,output=home/(name+'.npz'))
    beta=calibrate(m,synth(m,'noise',24),t.as_tensor(fromfile(home/'noise24.npz'),device=dev))
    (home/'temperatures.json').write_text(json.dumps(beta,indent=2))
    print('inverse-temp',beta,flush=True)
    del m
    if 'cuda' in dev:t.cuda.empty_cache()
def full_study(out):
    import gc,traceback
    from batchgpu import study
    from speed import main as check_runtime
    dev='cuda:0' if t.cuda.is_available() else 'cpu'
    for f in ['config.json','model.safetensors','tokenizer.json']:get('llama',f)
    for k in ('validation','train'):data(k)
    home=Path(out)/'fixed'
    try:
        create_arms(home,dev)
        expanded=lambda d:Extras(home,d)
        expanded(dev)
    except Exception as exc:
        traceback.print_exc()
        (home/'fit_error.txt').write_text(repr(exc))
        # Base treatments must remain available even if a calibration procedure fails.
        expanded=None
    gc.collect()
    if 'cuda' in dev:t.cuda.empty_cache()
    try:check_runtime(home,home/'noise24.npz',dev)
    except Exception as exc:
        traceback.print_exc()
        (home/'runtime_error.txt').write_text(repr(exc))
    gc.collect()
    if 'cuda' in dev:t.cuda.empty_cache()
    study(out,extra_builder=expanded)
