"""Private Kaggle scripts. Only the single self-contained file in runs is sent."""
from pathlib import Path
import tempfile,subprocess,sys,os,shutil,re,time,json,hashlib
def main():
    job,action=sys.argv[1:3]
    assert re.fullmatch('[a-z0-9]{2,20}',job)
    user=os.environ['RESEARCH_USER']
    Path('logs').mkdir(exist_ok=True)
    title='Bridge read '+job+' 26'
    slug=user+'/'+title.lower().replace(' ','-')
    code=Path('runs')/(job+'.py')
    d=Path('data')/job
    if action=='push':
        assert code.is_file() and b'KGAT_' not in code.read_bytes()
        stamp=hashlib.sha256(code.read_bytes()).hexdigest()
        compile(code.read_text(),str(code),'exec')
        print(job,stamp,flush=True)
        with tempfile.TemporaryDirectory(dir='cache') as td:
            shutil.copyfile(code,Path(td)/'run.py')
            acc=os.getenv('ACCELERATOR','NvidiaTeslaT4')
            meta=dict(id=slug,title=title,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=(acc!='cpu' and not acc.lower().startswith('tpu')),enable_tpu=acc.lower().startswith('tpu'),enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
            (Path(td)/'kernel-metadata.json').write_text(json.dumps(meta))
            subprocess.run(['kaggle','kernels','push','-p',td]+([] if acc=='cpu' else ['--accelerator',acc]),check=True)
            with open('logs/kaggle.txt','a') as f:print(time.strftime('%F %T'),job,slug,stamp,file=f)
    if action=='push':
        return subprocess.run([sys.executable,'src/watch.py',job],check=True)
    if action=='status':
        subprocess.run(['kaggle','kernels','status',slug]);return
    if action in ('poll','push'):
        for _ in range(500):
            v=subprocess.run(['kaggle','kernels','status',slug],text=True,capture_output=True)
            st=next((x for x in ('COMPLETE','ERROR','CANCEL','RUNNING','QUEUED') if x in v.stdout),'?')
            with open('logs/'+job+'.txt','a') as f:print(time.strftime('%F %T'),st,file=f)
            if st in ('COMPLETE','CANCEL','ERROR'):break
            time.sleep(24)
        else:return
        print(job,st,flush=True)
    if action in ('output','push','poll'):
        d.mkdir(exist_ok=True,parents=True)
        for _ in range(4):
            t=subprocess.run(['kaggle','kernels','output',slug,'-p',str(d),'--force'],capture_output=True)
            if not t.returncode:break
            time.sleep(20)
        print(job,len(list(d.glob('*'))),'files',flush=True)
if __name__=='__main__':main()
