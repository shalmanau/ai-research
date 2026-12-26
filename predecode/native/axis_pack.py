"""Package either BP model. Only frozen numeric presets, public URLs and original implementation code."""
from jobs import package
from pathlib import Path
import base64,zlib,hashlib,sys,json
def pack(job,tag):
    folder=Path('reports/native/axis')
    files=['runs/ifmthree.py']+['native/'+name+'.py' for name in
           'source texts stories llama external items ourdata ouro_stream axis_prefix axis_pilot axis_data axis_bench'.split()]
    prefix="""import base64,zlib,hashlib,json
sys.path.insert(0,str(TEMP/'native'))
"""
    for file in [folder/'inputs.json',folder/(tag+'-candidate.npz'),folder/(tag+'-signal.csv')]:
        raw=file.read_bytes();data=base64.b64encode(zlib.compress(raw,9)).decode('ascii')
        prefix+=f"raw=zlib.decompress(base64.b64decode({data!r}))\nassert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}\n"
        prefix+=f"p=Path({str(file)!r});p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)\n"
    body=prefix+f'tag={tag!r}\n'+"""
import axis_bench as b
from axis_pilot import candidates
plan=json.loads(Path('reports/native/axis/inputs.json').read_text())
_,key,best=candidates(tag)
_,j,_,v=b.SPEC[tag]
assert float(best[j])==v
if os.getenv('CHECK_ASSEMBLY'):
    print(tag,key,v,len(plan['names']['parts']),flush=True)
else:b.run(OUT,tag,plan,False)
"""
    package(files,body,'runs/'+job+'.py')
if __name__=='__main__':pack(*sys.argv[1:3])
