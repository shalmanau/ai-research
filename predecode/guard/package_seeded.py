from guard.package import *
def build(job,tag,device,n,seconds):
    names=SOURCES+RECEIPTS+['guard/'+p+'.py' for p in ('tree_engine','seeded','race_bound','price','test_seeded','run_seeded')]
    names+=['guard/histbank.cpp']
    b={n:Path(n).read_text() for n in names}
    b.update({'guard/__init__.py':'','thought/__init__.py':''})
    pre=Path('runs/cctree.py').read_text().split('bundle=',1)[0]
    pre+='bundle='+repr(b)+'\n'
    pre+=f'tag={tag!r};device={device!r};n={int(n)};seconds={int(seconds)}\n'
    pre+="""
for name,body in bundle.items():
    path=here/name;path.parent.mkdir(exist_ok=True,parents=True);path.write_text(body)
    if name.endswith('.py'):compile(body,name,'exec')
from guard.run_seeded import live,MODELS
MODELS['u']=('Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306','dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee')
try:
    if os.getenv('BY_SMOKE'):
        print('methods',len(bundle),tag,device,n)
    else:
        from guard.test_seeded import test,exhaustive
        test();exhaustive()
        live(device,n,seconds,tag)
finally:
    for p in here.glob("cm-hardware-*.json"):
        shutil.copyfile(p,out/p.name)
    os.chdir(out)
"""
    compile(pre,job,'exec')
    dst=Path('runs')/(job+'.py')
    if dst.exists() and dst.read_text()!=pre and (' '+job+' ') in Path('logs/kaggle.txt').read_text():raise FileExistsError('immutable launched run')
    dst.write_text(pre);print(job,len(pre),hashlib.sha256(pre.encode()).hexdigest())
if __name__=='__main__':
    build('cmcpu','q','cpu',12,10300)
    build('cmgpu','u','cuda',24,5500)
