"""Bundle the audited prompt lookup experiment into a single script. Inference only."""
import hashlib,sys
from pathlib import Path
FILES=['guard/'+p+'.py' for p in ('certificate','cliff','hf_guard','hardware','replicate')]+['thought/assets.py']
def make(job,tags,device='cpu',seconds=5800,tier='cpu'):
    code={n:Path(n).read_text() for n in FILES}
    code.update({'guard/__init__.py':'','thought/__init__.py':''})
    pre='''from pathlib import Path
import tempfile,sys,os,time,subprocess,importlib.metadata
root=Path(tempfile.mkdtemp(prefix='cb-study-'))
out=Path.cwd()
os.environ.update(CB_CACHE=str(root/'models'),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',
                  MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_DISABLE_TELEMETRY='1',
                  USE_TF='0',USE_FLAX='0')
sys.path.insert(0,str(root))
'''
    post='''
for n,body in modules.items():
    p=root/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(body)
    compile(body,str(p),'exec')
if os.getenv('CHECK_ASSEMBLY'):
    print('CB assembled')
else:
    try:matched=importlib.metadata.version('transformers')=='4.57.6'
    except importlib.metadata.PackageNotFoundError:matched=False
    if not matched:
        lib=root/'lib'
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-cache-dir',
             '--no-deps','--quiet','--target',str(lib),'transformers==4.57.6','tokenizers==0.22.1',
             'huggingface_hub==0.36.0','safetensors==0.6.2'],timeout=300,check=True)
        sys.path.insert(0,str(lib))
    import transformers as tf
    iu=tf.utils.import_utils
    for lib in ('torchvision','librosa','sklearn','torchaudio'):
        if hasattr(iu,'_'+lib+'_available'):setattr(iu,'_'+lib+'_available',False)
    tf.logging.set_verbosity_error()
    print('transformers',tf.__version__,flush=True)
    assert tf.__version__=='4.57.6'
    import guard.replicate as r
    for tag in TAGS:
        r.main(tag,out,device=DEVICE,seconds=SECONDS,threads=2,variant=TIER)
'''
    payload=pre+f'TAGS={tags!r};DEVICE={device!r};SECONDS={seconds};TIER={tier!r}\nmodules={code!r}\n'+post
    dest=Path('runs')/(job+'.py')
    compile(payload,str(dest),'exec')
    if dest.exists() and dest.read_text()!=payload:raise FileExistsError('use a new job name')
    dest.write_text(payload)
    print(job,len(payload),hashlib.sha256(payload.encode()).hexdigest())
if __name__=='__main__':make(sys.argv[1],sys.argv[2],*sys.argv[3:])
