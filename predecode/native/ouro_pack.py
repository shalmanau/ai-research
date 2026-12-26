"""Bundle the immutable first replication, O(1)-prefix cache, and input contracts."""
from jobs import CORE,package
from pathlib import Path
import json,sys
def pack(name):
    files=['native/'+part+'.py' for part in (CORE+' basepins family yfirst lee ytext external items assess ourdata ouro_stream ouro_tasks').split()]
    files+=['runs/ifmthree.py']
    contract=json.loads(Path('reports/native/ourdata/contract.json').read_text())
    body=f'plan={contract!r}\n'+"""
sys.path.insert(0,str(TEMP/'native'))
import ouro_tasks
if os.getenv('CHECK_ASSEMBLY'):
    print('Ouro assembled',flush=True)
    ouro_tasks.tiny()
else:
    ouro_tasks.run(OUT,plan)
"""
    package(files,body,'runs/'+name+'.py')
if __name__=='__main__':pack(sys.argv[1])
