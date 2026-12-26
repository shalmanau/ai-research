"""Read-only local audit of special ID handling and BP's one-coefficient claim."""
from pathlib import Path
import gc,struct,json,os,sys,hashlib
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
BASE=Path(__file__).resolve().parents[1]
MODELS={'muon':('LoopLM-Llama3Arch-2x10-Muon/tokenizer.json',128000,101,0.052490234375,5024.,True),
        'ouro':('ouro-tokenizer.json',0,456,.072265625,231.,False)}
BOS='<|begin_of_text|>'


def bf(hexstr):
    return struct.unpack('<f',b'\x00\x00'+bytes.fromhex(hexstr))[0]


def sha(x):
    return hashlib.sha256(x).hexdigest()


def check(tag,path):
    name,b,j,u,v,auto=MODELS[tag]
    tokenizer=BASE/'cache/native'/name
    tok=Tokenizer.from_file(str(tokenizer))
    assert tok.token_to_id(BOS)==b
    sample='One day'
    full=tok.encode(sample).ids
    bare=tok.encode(sample,add_special_tokens=False).ids
    marked=tok.encode(BOS+sample,add_special_tokens=False).ids
    assert b not in bare and marked==[b]+bare
    assert full==([b] if auto else [])+bare
    print(tag,'tokenizer',sha(tokenizer.read_bytes()),'default',full,'bare',bare,'explicit',marked)
    rec=json.loads((BASE/'reports/native/axis'/f'{tag}-patch.json').read_text())
    assert (rec['row'],rec['column'],rec['changed_parameters'],rec['changed_bytes'])==(b,j,1,2)
    assert (bf(rec['from_bytes']),bf(rec['to_bytes']))==(u,v)
    assert sum(a!=c for a,c in zip(bytes.fromhex(rec['from_bytes']),bytes.fromhex(rec['to_bytes'])))==2
    print(tag,'BF16 decoded',u,v,'ratio',v/u)
    if path is None or not path.is_file():
        print(tag,'no local checkpoint used for this file')
        return
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little');assert 0<n<1_000_000
        header=json.loads(f.read(n));assert rec['size']==path.stat().st_size
        e=header[rec['tensor']];out=header['lm_head.weight' if tag=='muon' else 'output.output.weight']
        lo,hi=e['data_offsets'];p,q=out['data_offsets']
        assert hi<=p or q<=lo
        assert e['shape']==out['shape'] and e['shape'][1]==1536 and e['dtype']==out['dtype']=='BF16'
        offset=8+n+lo+2*(b*1536+j)
        assert offset==rec['offset']
        f.seek(offset)
        assert f.read(2).hex()==rec['from_bytes']
        print(tag,'offset',offset,'non-overlapping input',lo,hi,'and output',p,q)
        # One dense row only. The remaining 1535 coefficients must stay untouched.
        f.seek(offset-2*j);raw=f.read(3072)
        row=struct.unpack('<1536f',b''.join(b'\x00\x00'+raw[i:i+2] for i in range(0,len(raw),2)))
        assert row[j]==u
        norm=sum(x*x for x in row)**.5
        after=(norm**2-u**2+v**2)**.5
        print(tag,'input norm',norm,'updated norm',after,'off-axis norm',(norm**2-u**2)**.5,
              'cos with sparse surrogate',v/after)
        if '--rehash' in sys.argv:
            a=hashlib.sha256();c=hashlib.sha256()
            f.seek(0)
            for i in range(0,rec['size'],4*1024*1024):
                x=f.read(4*1024*1024)
                a.update(x)
                if i<=offset<i+len(x):
                    k=offset-i
                    x=x[:k]+bytes.fromhex(rec['to_bytes'])+x[k+2:]
                c.update(x)
            assert a.hexdigest()==rec['input_sha'] and c.hexdigest()==rec['output_sha']
            print(tag,'sha verified by read-only streaming',a.hexdigest(),c.hexdigest())


if __name__=='__main__':
    check('muon',BASE/'cache/native/LoopLM-Llama3Arch-2x10-Muon/model.safetensors')
    gc.collect()
    extra=[Path(p) for p in sys.argv[1:] if p!='--rehash']
    check('ouro',extra[0] if extra else BASE/'cache/bp/model-00001-of-00001.safetensors')
