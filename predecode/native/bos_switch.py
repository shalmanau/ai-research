"""BP. Verify, write or reverse a two-byte BOS edit. Python 3.10+, standard library.

Only accepts the pinned Muon and Ouro checkpoints. The input is never opened for
writing. --output refuses all existing files. Without --output, only hashes are computed.
"""
import argparse,hashlib,json,math,os,struct,tempfile
from pathlib import Path
DEFAULTS={
    'muon':dict(file='model.safetensors',tensor='model.embed_tokens.weight',shape=[128256,1536],
       row=128000,column=101,old=.052490234375,new=5024.,offset=787221122,size=910706104,
       sha='17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0'),
    'ouro':dict(file='model-00001-of-00001.safetensors',tensor='embed.weight',shape=[250624,1536],
       row=0,column=456,old=.072265625,new=231.,offset=27584,size=2993361968,
       sha='8a91a2536b42f09d369cb087971d7ab141339b1739e6691845adeaa1d99711ab'),
}

def bf16(x):
    v=struct.pack('<f',float(x))
    if not math.isfinite(float(x)) or v[:2]!=bytes(2) or struct.unpack('<f',v)[0]!=float(x):
        raise ValueError('Expected an exactly representable BF16 number')
    return v[2:]
def fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for v in iter(lambda:f.read(1<<23),b''):h.update(v)
    return h.hexdigest()
def address(source):
    source=Path(source)
    if not source.is_file():raise ValueError('Input must be an existing safetensors file')
    size=source.stat().st_size
    choices=[(tag,p) for tag,p in DEFAULTS.items() if p['size']==size]
    if len(choices)!=1:raise ValueError('Input size does not match the two supported checkpoint revisions')
    tag,p=choices[0]
    with source.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0]
        if length>100000:raise ValueError('Unsupported header')
        z=json.loads(f.read(length))[p['tensor']]
    shape=z['shape'];lo,hi=z['data_offsets']
    if z['dtype']!='BF16' or shape!=p['shape'] or 2*math.prod(shape)!=hi-lo:
        raise ValueError('Wrong tensor')
    point=8+length+lo+2*(p['row']*shape[1]+p['column'])
    if point!=p['offset']:raise ValueError('Wrong file layout')
    return tag,p
def convert(source,out=None,reverse=False):
    """Check both complete streams, even in a dry run. Verify original against pinned SHA."""
    tag,p=address(source)
    a,b=bf16(p['old']),bf16(p['new'])
    if reverse:a,b=b,a
    def write(file):
        hi=hashlib.sha256();ho=hashlib.sha256()
        changed=used=n=0
        with Path(source).open('rb') as f:
            for v in iter(lambda:f.read(1<<22),b''):
                hi.update(v)
                j=p['offset']-n
                if 0<=j<len(v):
                    if v[j:j+2]!=a:raise ValueError('Source value does not match intended direction')
                    changed+=sum(x!=y for x,y in zip(a,b))
                    v=v[:j]+b+v[j+2:];used+=1
                n+=len(v)
                ho.update(v)
                if file is not None:file.write(v)
        if used!=1 or changed!=2 or n!=p['size']:raise RuntimeError('Invalid edit count or file length')
        x=hi.hexdigest();y=ho.hexdigest()
        if (y if reverse else x)!=p['sha']:raise ValueError('The complete source is not the expected version')
        return dict(model=tag,tensor=p['tensor'],row=p['row'],column=p['column'],offset=p['offset'],
               reverse=reverse,from_bytes=a.hex(),to_bytes=b.hex(),changed_bytes=changed,
               changed_parameters=used,input_sha=x,output_sha=y,size=n)
    if out is None:return write(None)
    out=Path(out)
    if os.path.lexists(out):raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest=Path(temp)/p['file']
        with dest.open('xb') as f:info=write(f)
        if fingerprint(dest)!=info['output_sha']:raise OSError('Disk verification failed')
        # A hard link in this same directory makes publication atomic without overwriting a path.
        os.link(dest,out)
    return info
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--reverse',action='store_true')
    args=parser.parse_args()
    print(json.dumps(convert(args.source,args.output,args.reverse),indent=2))
if __name__=='__main__':main()
