"""Portable full-precision network package and independent decoder fixtures."""
from pathlib import Path
import numpy as np
import json,sys,hashlib
from wasm_kernel import build
root=Path(__file__).absolute().parents[2]
sys.path[:0]=[str(root),str(root/'budget')]
def save(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')))
def sha(bytes0):return hashlib.sha256(bytes0).hexdigest()
def load(path):
    import torch as t
    from network import Config,Decoder
    from tokenizers import Tokenizer
    t.set_num_threads(1)
    cfg=json.loads(path.with_suffix('.json').read_text())
    m=Decoder(Config(**cfg['config'])).eval()
    m.load_state_dict(t.load(path,map_location='cpu',weights_only=True),strict=True)
    tok=Tokenizer.from_file(str(root/'budget'/'stories4096.json'))
    assert tok.get_vocab_size()==m.cfg.vocab
    return m,cfg,tok
def encode(path,m,cfg):
    weights={};buf=bytearray()
    for name,value in list(m.state_dict().items())+[('cos',m.cos[:m.cfg.T+1]),('sin',m.sin[:m.cfg.T+1])]:
        v=value.detach().cpu().contiguous().numpy().astype('<f4')
        assert np.isfinite(v).all()
        weights[name]=[len(buf),int(v.size)]
        buf.extend(v.tobytes())
    lex=json.loads((root/'budget'/'stories4096.json').read_text())['model']
    assert lex.get('type')=='BPE'
    body=dict(config=cfg['config'],mode=cfg['mode'],weights=weights,run=cfg['run'],source=sha(path.read_bytes()),
              sha=sha(buf),lex={k:lex[k] for k in ('merges','vocab')},tokens=cfg['tokens'],params=cfg['parameters'])
    return body,bytes(buf),build()
phrases=[
    'Once upon a time, a little girl named Lucy went to the',
    'Tom was looking for his red ball. He looked under the table, but it was not there.',
    "It was raining, so Lena opened her",
    "Sam didn't want to go. He felt",
    'The sun came out and the snow began to',
    'Весна 😄  • 1,234.56!?\nChat  test.  ',
    'A','А','<eos>\nLily asked, "Where is my cat?"',
    '\t\t  ABC\n\n123４５６ <unk> <eos>   ',
    '𐐷 Ångström l’été 她问  語',
    " I’m here. We'll use his father's watch. I'm \t\t\tgoing!",
    '\r\nThe red fox jumped over the lazy dog.\n\nNew line.\t \n',
    'Happy, happy, happy! Here comes a kitten.'*4,
    '0123456789'*9,
]
def fixtures(m,cfg,tok):
    import torch as t
    out=[]
    with t.inference_mode():
        for i,s in enumerate(phrases):
            w=tok.encode(s,add_special_tokens=False).ids
            test=dict(text=s,ids=w,decode=tok.decode(w,skip_special_tokens=False))
            if i>=6 and i not in (7,11,13,14):out.append(test);continue
            k=[3,5,7,9,10,12][i%6];hint=[9,5,4,9,7,10][i%6]
            ids=w[:cfg['config']['T']];u=t.tensor([ids])
            states=m(u,k,cfg['mode'],hint,retain=True)
            logits=m.read(states[-1])[0]
            before=t.stack([m.read(z[:,-2:])[0,-1] for z in states[1:]])
            scores=logits[-1]
            nll=float(t.nn.functional.cross_entropy(logits[:-1],u[0,1:])) if len(ids)>1 else None
            radii=[float(z[0,0].norm()) for z in states[1:]]
            test.update(k=k,hint=hint,take=len(ids),rad=radii,logits=scores.tolist(),nll=nll,choices=before.argmax(-1).tolist())
            out.append(test)
    return out
def main(path,out):
    path=Path(path);out=Path(out);out.mkdir(exist_ok=True,parents=True)
    m,cfg,tok=load(path)
    body,data,kernel=encode(path,m,cfg)
    save(out/'model.json',body)
    (out/'model.f32').write_bytes(data)
    (out/'matrix.wasm').write_bytes(kernel)
    save(out/'checks.json',fixtures(m,cfg,tok))
    print(path,body['source'],'to',body['sha'],len(data),len(kernel),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
