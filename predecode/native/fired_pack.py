"""Build a combined AQ and BC evaluation, leaving the frozen AQ measurements unchanged."""
import json,base64,hashlib,sys
from pathlib import Path
import distant_pack
from jobs import make
def frozen():
    plans=Path('reports/native')
    a=json.loads((plans/'knob-extra/plan.json').read_text())
    b=json.loads((plans/'knob/message-choice.json').read_text())
    c=json.loads(Path('transfer/results/ring/impulse/muon/711043/choice.json').read_text())
    radial=dict(c['selected']);radial['matrix']=str(radial.pop('j'))+'.mlp.up_proj'
    assert c['seed']==711043
    preset=dict(az=a['grid-24.0'],feedback=b['feedback'],radial=radial)
    root=plans/'edit'
    root.mkdir(exist_ok=True,parents=True)
    (root/'frozen.json').write_text(json.dumps(preset,indent=2)+'\n')
    return root/'frozen.json'
def combined(job,body,more):
    extra="""import az_bench,gc
"""
    for key,path in [('frozen.json',frozen()),('dose.f32',Path('reports/native/dose/dose.f32'))]:
        raw=path.read_bytes()
        extra+=f"x=base64.b64decode({base64.b64encode(raw).decode()!r})\nassert hashlib.sha256(x).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}\nPath('signals/{key}').write_bytes(x)\n"
    check="if os.getenv('CHECK_ASSEMBLY'):"
    assert body.count(check)==1
    body=body.replace(check,extra+check).replace("distant.run(OUT,'ru','cpu',True,known['ru'])","az_bench.smoke()")
    body+="""
gc.collect()
if ng:t.cuda.empty_cache()
tasks([lambda dev:az_bench.worker(OUT,dev,'pg',known),lambda dev:az_bench.worker(OUT,dev,'ru',known)])
"""
    more+=' basepins family yfirst lee ytext external items assess knob knob_batch knob_model dose az_bench'
    assert len(set(more.split()))==len(more.split())
    make(job,body,more)
if __name__=='__main__':
    distant_pack.make=combined
    distant_pack.run(sys.argv[1])
