"""Same frozen inference workflow as CL with the extra payload round-trip."""
from pathlib import Path
import ast,sys,hashlib
def main(name='ctqwen'):
    old=Path('runs/clqwen.py').read_text()
    head,s=old.split('modules=',1)
    body,end=s.split('\nfor n,body in modules.items():',1)
    files=ast.literal_eval(body)
    files['guard/packet.py']=Path('guard/packet.py').read_text()
    files['guard/race_live.py']=files['guard/race_live.py'].replace('from guard.race_sparse import compare','from guard.packet import compare')
    assert 'from guard.packet import compare' in files['guard/race_live.py']
    end=end.replace('ck-uq.json.gz','ct-uq.json.gz')
    assert 'ct-uq.json.gz' in end
    code=head+'modules='+repr(files)+'\nfor n,body in modules.items():'+end
    compile(code,name,'exec')
    dest=Path('runs')/(name+'.py')
    if dest.exists() and dest.read_text()!=code:raise FileExistsError('use a new job name')
    dest.write_text(code)
    print(name,len(code),hashlib.sha256(code.encode()).hexdigest())
if __name__=='__main__':main(*sys.argv[1:])
