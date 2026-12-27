"""Application portion for the standalone offline/online reproduction.
Use python -m intsafe.package_example to generate report/ghost.py.
"""
import argparse,json,os,tempfile,hashlib,urllib.request
from pathlib import Path
import numpy as np
import onnxruntime as rt
def retrieve(entry,path,offline):
    url,size,h=entry
    def audit(p):
        if not p.is_file() or p.stat().st_size!=size:raise RuntimeError('wrong size: '+str(p))
        with open(p,'rb') as f:
            s=hashlib.sha256()
            for chunk in iter(lambda:f.read(1024*1024),b''):s.update(chunk)
        if s.hexdigest()!=h:raise RuntimeError('wrong SHA-256: '+str(p))
        return p
    if path.exists():return audit(path)
    if offline:raise FileNotFoundError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    print('Downloading',path.name,'(%.1f MB)'%(size/1e6),flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest=Path(tmp)/'download'
        with urllib.request.urlopen(url,timeout=180) as response,open(dest,'xb') as f:
            for chunk in iter(lambda:response.read(1<<20),b''):f.write(chunk)
        audit(dest)
        os.link(dest,path)
    return path
def demo():
    from tokenizers import Tokenizer
    parser=argparse.ArgumentParser(description='Verify a rejected speculative token on a real INT8 ONNX causal LM.')
    parser.add_argument('--model',choices=['smol','qwen'],default='smol')
    parser.add_argument('--document',type=int,help='zero-based row of LAMBADA en/test')
    parser.add_argument('--prompt',help='optional plain-text prefix instead of the public test document')
    parser.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'ghost-int8')
    parser.add_argument('--offline',action='store_true',help='refuse network access')
    parser.add_argument('--repair',action='store_true',help='also try the fused and position-local 2-token verifier')
    parser.add_argument('--write-verifier',type=Path,help='write the new verifier graph exclusively')
    parser.add_argument('--width',type=int,choices=[2,8],default=2,help='exported verification width, 2 by default')
    parser.add_argument('--check',action='store_true',help='test the example from the paper on a matching CPU')
    parser.add_argument('--mass',type=int,choices=range(2,33),metavar='N',help='sum N candidate masses with full softmax denominators, 2 to 32')
    parser.add_argument('--temperature',type=str,default='1',help='temperature for --mass, from 0.05 to 10')
    parser.add_argument('--only-mass',action='store_true',help='omit the rejected-word test')
    args=parser.parse_args()
    if args.only_mass and (not args.mass or args.check):parser.error('--only-mass needs --mass and excludes --check')
    if args.mass:
        try:temperature=Fraction(args.temperature)
        except (ValueError,ZeroDivisionError):parser.error('invalid temperature')
        if not Fraction(1,20)<=temperature<=10:parser.error('use 0.05 to 10')
    if args.document is not None and args.prompt is not None:parser.error('choose one prompt source')
    if args.check and (args.prompt is not None or args.document not in (None,2441) or args.model!='smol'):
        parser.error('--check uses SmolLM2, document 2441')
    if args.write_verifier and args.write_verifier.exists():raise FileExistsError(args.write_verifier)
    tag=args.model;root=args.cache
    row=args.document if args.document is not None else (2441 if tag=='smol' else 135)
    manifest=CATALOG[tag];files=manifest['files']
    def fetch(k):return retrieve(files[k],root/(tag+'-'+k.split('/')[-1]),args.offline)
    print(manifest['model'],rt.__version__,'CPUExecutionProvider, one thread, greedily decoded')
    tok=Tokenizer.from_file(str(fetch('tokenizer.json')))
    cfg=json.loads(fetch('config.json').read_text())
    if args.prompt is None:
        import pyarrow.parquet as pq
        p=retrieve(CATALOG['data'],root/'lambada.parquet',args.offline)
        data=pq.ParquetFile(p).read(columns=['text'],use_threads=False).column('text')
        if not 0<=row<len(data):raise IndexError(row)
        ids=tok.encode(data[row].as_py(),add_special_tokens=False).ids[:32]
        print('Document',row,'prefix',len(ids),'tokens')
    else:
        ids=tok.encode(args.prompt,add_special_tokens=False).ids
        if not 1<=len(ids)<=512:parser.error('use 1 to 512 tokens')
    def word(t):return tok.decode([t],skip_special_tokens=False)
    m=fetch('onnx/model_int8.onnx')
    print('model SHA-256 verified',files['onnx/model_int8.onnx'][2],flush=True)
    base=session(str(m),True,1)
    z,C,_=forward(base,blank(base,cfg),ids,True)
    p=state_hash(C);a=int(z[-1].argmax())
    ref,K,_=forward(base,C,[a],True)
    r,b,c=top(ref[0])
    def test(name,model):
        print('\n'+name)
        print('same prefix cache',p)
        print('visible token',repr(word(a)),'ordinary next choice',repr(word(r)))
        mappings=[]
        for t in (r,b,c):
            f,_,_=forward(model,C,[a,t]);q=record(f[0])
            ok='ACCEPTED' if q['token']==t else 'rejected'
            print('  proposal',repr(word(t)),'->',repr(word(q['token'])),ok,'gap=%.6f'%q['gap'])
            mappings.append(q['token'])
        w=check(base,model,C,a,b,c,r,K)
        assert mappings[1:]==[t['pred']['token'] for t in w['trials']]
        assert state_hash(C)==p
        print('cache elements changed after cropping:',w['retained']['changed'])
        for t in w['trials']:print('  retained KV for',repr(word(t['query'])),t['kv'])
        text=[]
        if w['eligible']:
            for j,side in enumerate(('left','right')):
                pieces=[a,r]+[step[side]['token'] for step in w['steps']]
                text.append(tok.decode(pieces,skip_special_tokens=False))
                print('  discarded',repr(word((b,c)[j])),'->',repr(text[-1]))
            rev=check(base,model,C,a,c,b,r,K)
            for x,y in zip(w['steps'],rev['steps']):
                assert x['left']['hash']==y['right']['hash'] and x['right']['hash']==y['left']['hash']
            assert len(rev['steps'])==len(w['steps'])
            print('Reverse order agreed. After restoring one row, next logit hashes agree:',w['reset'][0]['hash'])
        else:
            print('The two offers do not both yield the canonical correction. No conditional comparison.')
        return w,text
    def measure(name,model):
        if not args.mass:return
        mult=1/temperature
        def prob(u,t):
            z=u.astype('f8')
            e=np.exp((z-z.max())/float(temperature))
            return float(e[t]/e.sum())
        chosen=top(ref[0],args.mass)
        evidence=Fraction(0)
        numerical=0.;control=0.
        print('\n'+name+' | full denominators | T =',float(temperature))
        print('  Offered token / one-step probability / block probability')
        hashes=set()
        for b0 in chosen:
            v,_,_=forward(model,C,[a,b0])
            assert len(v)==2 and np.isfinite(v).all() and len(v[0])==len(ref[0])
            hashes.add(sha(v[0].tobytes()))
            entry={'upper_histogram':rounded(v[0],b0)}
            lower=verify_histogram(entry,len(v[0]),mult.numerator,mult.denominator)
            p0,p1=prob(ref[0],b0),prob(v[0],b0)
            assert float(lower)<=p1+1e-12
            print('  %s  %.8f  %.8f'%(repr(word(b0)),p0,p1))
            evidence+=lower;numerical+=p1;control+=p0
        assert state_hash(C)==p and control<=1+1e-12
        units=evidence.numerator*10**12//evidence.denominator
        print('distinct first logit vectors',len(hashes),'out of',args.mass,'| vocab',len(v[0]))
        print('one-step sum %.9f  block sum %.9f'%(control,numerical))
        print('certified block sum >= %d / 10^12'%units)
        print('CERTIFIED EXCESS' if evidence>1 else 'No excess certified by this subset.')
    measure('Original',base)
    if not args.only_mass:w,text=test('Original graph',base)
    if args.check:
        assert text==["I don't think","I don't know"],'different result in this runtime or on this CPU'
    if args.repair or args.write_verifier:
        for k in sorted(({2} if args.repair else set())|({args.width} if args.write_verifier else set())):
            print('Building aligned verifier, width',k,flush=True)
            blob,details=rewrite_window(m.read_bytes(),k)
            graph,how=ragged(blob,k,True,True)
            del blob
            print('preserved integer matmuls',details['matmuls'],'attention blocks',how['attentions'])
            if k==2 and args.repair:
                q=session(graph,True,1)
                measure('Aligned',q)
                if not args.only_mass:result,_=test('Aligned verification graph',q)
                if not args.only_mass:print('Retained KV differences vs one-token reference',result['from_clean'])
                if args.check:assert result['eligible'] and not result['changed'] and result['from_clean']==[0,0]
            if k==args.width and args.write_verifier:
                with args.write_verifier.open('xb') as f:f.write(graph)
                print('wrote',args.write_verifier,sha(graph))
if __name__=='__main__':demo()
