"""Reduce memory by widening four BF16s exactly in the SIMD dot kernel. No quantization."""
import sys,json,hashlib,base64,struct
from pathlib import Path
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C.parent/'live'))
from wasm_kernel import source
ROOT=Path('cache/native/LoopLM-Llama3Arch-2x10-Muon')
def kernel():
    import wasmtime
    wat=source(2)
    for k in (0,1):
        a=f'(v128.load offset={16*k} (local.get $B))'
        b=f'(i32x4.shl (v128.load16x4_u offset={8*k} (local.get $B)) (i32.const 16))'
        assert wat.count(a)==1
        wat=wat.replace(a,b)
    site='(local.set $B (i32.add (local.get $B) (i32.const 32)))'
    assert wat.count(site)==1
    wat=wat.replace(site,site.replace('32)))','16)))'))
    buf=bytes(wasmtime.wat2wasm(wat))
    wasmtime.Module.validate(wasmtime.Engine(),buf)
    return buf
def metadata():
    dest=C/'spec.json';first=ROOT/'model.safetensors'
    with first.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0];spec=json.loads(f.read(n))
    sb=2**24
    h=hashlib.sha256();parts=[]
    with first.open('rb') as inp:
        for chunk in iter(lambda:inp.read(sb),b''):
            h.update(chunk);parts.append(hashlib.sha256(chunk).hexdigest())
    assert h.hexdigest()=='17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0'
    gg=(ROOT/'tokenizer.json').read_bytes()
    title='Mihara-bot/LoopLM-Llama3Arch-2x10-Muon'
    rev='a61a18bab07d1f2fd09aa59fa76a47a17185aeb8'
    u=Path('reports/native/dose/dose.f32').read_bytes()
    assert len(u)==528 and hashlib.sha256(u).hexdigest()=='a9e34368871879fee13f4e240c64449134d88bb8ace61fce5053329a6f1b9965'
    pack=lambda x:base64.b64encode(x).decode()
    weights={k:[a['data_offsets'][0]+n+8,a['data_offsets'][1]-a['data_offsets'][0],*a['shape']]
        for k,a in spec.items() if k!='__metadata__'}
    assert all(a['dtype']=='BF16' for k,a in spec.items() if k!='__metadata__')
    obj=dict(title=title,revision=rev,weights=weights,sha=h.hexdigest(),size=first.stat().st_size,
              token_sha=hashlib.sha256(gg).hexdigest(),token_size=len(gg),part=sb,checks=parts,
              pulse=pack(u),kernel=pack(kernel()))
    dest.write_text(json.dumps(obj,separators=(',',':')))
    print('full checkpoint',obj['size'],'chunks',len(parts),'SIMD bytes',len(kernel()),flush=True)
if __name__=='__main__':metadata()
