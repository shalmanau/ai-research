"""Package ONNX graph changes as source references plus new protobuf fields.
No original weights are embedded. No protobuf runtime is needed to apply the edits.
"""
import base64,zlib,hashlib,struct,sys,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(a):return hashlib.sha256(a).hexdigest()
def varint(buf,i):
    v=0
    for j in range(10):
        b=buf[i+j];v|=(b&127)<<(7*j)
        if b<128:return v,i+j+1
    raise ValueError('bad varint')
def fields(buf,l,r):
    while l<r:
        start=l
        key,l=varint(buf,l);wire=key&7;pos=l
        if wire==0:_,l=varint(buf,l)
        elif wire==2:
            n,pos=varint(buf,l);l=pos+n
        elif wire in (1,5):l+=8 if wire==1 else 4
        else:raise ValueError(wire)
        assert start<l<=r
        yield key>>3,start,pos,l
    assert l==r
def spans(a):
    for num,start,pos,end in fields(a,0,len(a)):
        if num!=7:yield start,end,False
        else:
            yield start,pos,False
            for field,s,_,e in fields(a,pos,end):yield s,e,field==5
def patch(src,lookup,target):
    view=memoryview(target);add=bytearray();refs=0;z=bytearray();raw=0;copied=0
    def flush():
        if add:z.extend(b'+'+struct.pack('<I',len(add)));z.extend(add);add.clear()
    for s,e,initializer in spans(target):
        b=view[s:e];at=lookup.get(sha(b))
        if at is None:
            # Newly introduced constants are ONNX shape metadata or column sums.
            assert len(b)<131072
            if initializer:
                assert b'__cz.' in bytes(b) or b'__rg' in bytes(b) or len(b)<2048
            add.extend(b);raw+=len(b)
        else:
            assert memoryview(src)[at:at+len(b)]==b
            flush();z.extend(b'='+struct.pack('<II',at,len(b)));refs+=1;copied+=len(b)
    flush()
    assert copied+raw==len(target) and copied>0.98*len(src)
    b=base64.b85encode(zlib.compress(z,9)).decode('ascii')
    print('segments',refs,'from base',copied,'new bytes',raw,'encoded',len(b),flush=True)
    return b
def build(p,folder):
    table=json.loads((ROOT/'intsafe/decoder_files.json').read_text())
    source=table['smol']['files']['onnx/model_int8.onnx']
    src=p.read_bytes()
    assert sha(src)==source[-1] and len(src)==source[1]
    index={sha(memoryview(src)[a:b]):a for a,b,_ in spans(src)}
    def read(g):return json.load(gzip.open(ROOT/('data/'+g+'local/'+g+'-smol.json.gz')))
    ddk=read('dd');dk=read('dk');dm=read('dm')
    refs={'verify2':('One sequence, verification width two',json.dumps(ddk['setup'])),
          'verify8':('One sequence, verification width eight',dk['aligned']),
          'batch8':('Eight equal-length requests, separate output projections',dm['graphs']['fixed']),
          'local8':('Eight equal-length requests, shared output projection',dm['graphs']['local'])}
    cards={}
    for k,(message,old) in refs.items():
        b=(folder/(k+'.onnx')).read_bytes();h=sha(b);print(k,h)
        assert h in old
        cards[k]=(message,len(b),h,patch(src,index,b));del b
    r=ROOT/'report'
    script=(r/'patch.template').read_text().replace('@@SOURCE@@',repr(source)).replace('@@CARDS@@',repr(cards))
    notice='Modified ONNX model graphs, 27 December 2026. Source weights by Hugging Face, original export by onnx-community.\nBase model https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct, Apache-2.0.\n\n'+(r/'Apache-2.0.txt').read_text()
    script=script.replace('@@COPYRIGHT@@',repr(notice))
    compile(script,'graphs.py','exec')
    target=r/'graphs.py';target.write_text(script)
    print(target.name,len(script),sha(target.read_bytes()))
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
