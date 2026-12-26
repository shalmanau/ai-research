"""Keep both shared blocks exactly. Retain the embedding and readout rows used by the lab."""
from pathlib import Path
import base64,zlib,hashlib,sys,json,shutil,re
ROOT=Path(__file__).resolve().parents[2]
C=Path(__file__).resolve().parent
CACHE=ROOT/'cache'/'weight'
D=1536
M=ROOT/'cache'/'native'/'LoopLM-Llama3Arch-2x10-Muon'/'model.safetensors'
def js(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
def sha_bytes(u):return hashlib.sha256(u).hexdigest()
def build_core():
    CACHE.mkdir(exist_ok=True,parents=True)
    spec=json.loads((C.parent/'original'/'spec.json').read_text())
    data=json.loads((C/'recordings.json').read_text())
    header=spec['weights'];start=header['model.layers.layers.0.input_layernorm.weight'][0]
    addr=header['model.layers.layers.0.mlp.up_proj.weight'][0]+(3051*D+762)*2
    assert addr==830414764
    words=set();out=set()
    for entry in data['prompts']:
        words.update(entry['ids'])
        for r in entry['rows']:
            for values in r['top'].values():out.update(v[0] for v in values)
    for group in data['combo']['entries']:
        for entry in group:
            words.update(entry['ids']);out.add(entry['goal'])
    words=sorted(words);out=sorted(out)
    info={k:spec[k] for k in ('title','revision','size','sha','kernel','weights')}
    info.update(inputs=words,outputs=out,start=start,address=addr,wordLength=2*D)
    with M.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==spec['sha']
        f.seek(start)
        core=f.read()
        assert core[addr-start:addr-start+2]==bytes.fromhex('fe3e')
        info['coreSize']=len(core)
        def take(offset,i):
            f.seek(offset+2*i*D)
            x=f.read(2*D);assert len(x)==2*D
            return x
        info['inputAt']=len(core)
        core+=b''.join(take(header['model.embed_tokens.weight'][0],i) for i in words)
        info['outputAt']=len(core)
        core+=b''.join(take(header['lm_head.weight'][0],i) for i in out)
    block=4*2**20
    parts=[]
    for i,off in enumerate(range(0,len(core),block)):
        buf=core[off:off+block]
        packed=zlib.compress(buf,2)
        assert zlib.decompress(packed)==buf
        (CACHE/f'piece-{i:02d}.deflate').write_bytes(packed)
        parts.append([off,len(buf),sha_bytes(buf)])
    info.update(total=len(core),parts=parts,core_sha=sha_bytes(core))
    print('kept both blocks, rows',len(words),len(out),'core',info['coreSize'],'total',info['total'],'sha256',info['core_sha'],flush=True)
    (C/'weights.json').write_text(js(info))
def bundle(dest,embedded=False):
    code='\n'.join(f.read_text() for f in [C.parent/'original'/'decoder.js',C/'small.js',C/'thread.js'])
    spec=json.loads((C/'weights.json').read_text())
    data=json.loads((C/'recordings.json').read_text())
    assert len(data['prompts'])==24 and all(len(r['rows'])==4 for r in data['prompts'])
    values=dict(DATA=js(data),META=js(spec),CODE=js(code),RUNTIME=(C/'app.js').read_text(),
        CSS=(C/'page.css').read_text(),LICENSE=(C/'APACHE-2.0.txt').read_text().replace('&','&amp;').replace('<','&lt;'),
        BUILTIN='true' if embedded else 'false',
        MODEL='https://huggingface.co/'+spec['title']+'/tree/'+spec['revision'],
        FILE='https://huggingface.co/'+spec['title']+'/resolve/'+spec['revision']+'/model.safetensors?download=true')
    src=(C/'index.src').read_text()
    html=re.sub('__([A-Z]+)__',lambda m:values[m.group(1)],src)
    assert not re.findall(r'__[A-Z]+__',html)
    a,b=html.split('<!--packed-->')
    with Path(dest).open('wb') as f:
        f.write(a.encode())
        if embedded:
            for i,_ in enumerate(spec['parts']):
                payload=(CACHE/f'piece-{i:02d}.deflate').read_bytes()
                f.write(f'<script type="application/octet-stream" id="bin-{i}">'.encode())
                f.write(base64.b64encode(payload));f.write(b'</script>\n')
        f.write(b.encode())
    with Path(dest).open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    print(Path(dest).name,Path(dest).stat().st_size,h)
if __name__=='__main__':
    if 'core' in sys.argv:build_core()
    if 'lite' in sys.argv:bundle(C.parent/'weight.html')
    if 'offline' in sys.argv:bundle(CACHE/'OneWeight.html',True)
