"""DG. Does a table of teacher-forced two-step scores sum to one?
Keep the entire softmax denominator. Do not mask the tail or normalize across offers.
"""
from intsafe.decoder import (inputs,cpu_meta,sha,state_hash,session,blank,record,forward,top,
                             np,rt,gzip,Path,time,json,sys,gc,random)
from intsafe.decoder_staged import trim,write
from itertools import combinations
import math,base64,zlib
TEMPS=[1.,.8,.5,.2,.1,.05,.01,.001]
def selfprob(logits,id):
    x=logits.astype('f8')
    center=x.max()
    return [float(np.exp((x[id]-center)/t)/np.exp((x-center)/t).sum()) for t in TEMPS]
def rounded(v,token):
    # A reversible compressed histogram of rounded-up differences in units of 1/4096.
    # This exports neither model coefficients nor input token IDs.
    d=np.ceil(np.nextafter((v.astype('f8')-float(v[token]))*4096.,np.inf))
    d[v==v[token]]=0
    assert np.max(abs(d))<2**31
    k,n=np.unique(d.astype(np.int32),return_counts=True)
    b=np.c_[k,n].astype('<i4').tobytes()
    return base64.b64encode(zlib.compress(b,9)).decode()
def proof(q):
    # The inequality exp(x) <= (1-x/2**24)**(-2**24) is used only for T=1.
    # Round up the base and each product. All operands after the reciprocal are positive.
    t=np.frombuffer(zlib.decompress(base64.b64decode(q)),dtype='<i4').reshape(-1,2)
    assert len(t)>0 and min(t[:,1])>0
    z=t[:,0].astype('f8')*(2.**-36)
    assert z.min()>-1 and z.max()<.00003
    z=np.nextafter(1./(1.-z),np.inf) # 1-z exact for the stored dyadic bins
    for _ in range(24):z=np.nextafter(z*z,np.inf)
    sums=np.nextafter(z*t[:,1],np.inf)
    # Error bound for summation of nonnegative normal binary64 numbers.
    upper=np.nextafter(sums.sum()*(1+(len(z)+4)*2.**-51),np.inf)
    return int(t[:,1].sum()),float(np.nextafter(1/upper,-np.inf))
def pairvals(offers):
    out=[]
    for i,j in combinations(range(3),2):
        a,b=[offers[k] for k in (i,j)]
        l=a['head'][i]-a['head'][j]
        r=b['head'][j]-b['head'][i]
        out.append(dict(pair=[i,j],self_gaps=[l,r],mass=1/(1+math.exp(-l))+1/(1+math.exp(-r))))
    return out
def go(dest,src,root='AUTO',scratch='NONE',extra=20):
    extra=int(extra);src=Path(src)
    if root=='AUTO':root=None
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    old=json.loads(gzip.decompress(src.read_bytes()))
    assert old['flag'] and old['count']==len(old['runs'])==192 and old['start']==32
    assert old['cpu']==cpu_meta() and old['version']==rt.__version__
    tag=old['tag'];tic=time.monotonic()
    def clock():return round(time.monotonic()-tic,4)
    def log(*a):print(tag,*a,clock(),flush=True)
    item,cfg,tok,items,blob=inputs(tag,32,192,root)
    assert item==old['model']
    net=session(blob,True,old['threads']);del blob;trim()
    empty=blank(net,cfg)
    d=dict(tag=tag,cpu=old['cpu'],version=rt.__version__,seconds=clock(),model=item,
        start=32,count=192,flag=True,runs=[],complete=False,threads=old['threads'],source=src.name,
        temperatures=TEMPS,extra=extra,proofs=[])
    previous=0
    if dest.exists():
        r=json.loads(gzip.decompress(dest.read_bytes()))
        for k in ('tag','cpu','model','version','threads','start','count','extra'):assert r[k]==d[k]
        d['runs']=r['runs'];previous=r['seconds']
    def save():d['seconds']=clock()+previous;write(dest,d)
    def init(num):
        i,ids=items[num];r=old['runs'][num]
        assert i==r['document'] and r['ids_digest']==sha(np.asarray(ids,dtype='<i4').tobytes())
        if scratch=='NONE':
            z,C,_=forward(net,empty,ids[:32],True)
            assert int(z[-1].argmax())==r['a']
            u,_,_=forward(net,C,[r['a']]);ref=u[0]
        else:
            with np.load(Path(scratch)/(str(i)+'.npz'),allow_pickle=False) as archive:
                C={k:archive[k] for k in archive if k!='refs'};ref=archive['refs'][0]
        assert state_hash(C)==r['digest'] and record(ref)==r['serial'][0] and top(ref)==r['candidates']
        return C,r,ref
    def offer(C,r,b):
        z,_,dt=forward(net,C,[r['a'],b])
        h=record(z[0]);f=top(z[0])
        if b in r['candidates']:
            j=r['candidates'].index(b);old=r['arms']['base']['two']['outputs'][j]
            assert all(old[k]==h[k] for k in h) and old['candidate']==b
        return dict(b=b,first=h,seconds=dt,second=record(z[1]),p=selfprob(z[0],b),head=z[0][r['candidates']].tolist()),z[0]
    def sums(rows):return [math.fsum(w['p'][j] for w in rows) for j in range(len(TEMPS))]
    for num in range(len(d['runs']),192):
        C,r,ref=init(num)
        offers=[offer(C,r,b)[0] for b in r['candidates']]
        rec=dict(document=r['document'],state=r['digest'],a=r['a'],size=len(ref),
                  offers=offers,pair=pairvals(offers),mass=sums(offers),names=r['names'],
                  causal=[float(np.exp((ref.astype('f8')-ref.max())/t)[r['candidates']].sum()/np.exp((ref.astype('f8')-ref.max())/t).sum()) for t in TEMPS])
        d['runs'].append(rec)
        if num<2 or not (num+1)%16:
            log('row',num+1,'mass>1.01',sum(q['mass'][0]>1.01 for q in d['runs']),'max',max(q['mass'][0] for q in d['runs']));save()
    order=sorted(range(192),key=lambda j:-d['runs'][j]['mass'][0])
    for h,num in enumerate(order[:extra]):
        m=d['runs'][num]
        if 'more' in m:continue
        C,r,ref=init(num)
        ids=top(ref,16)
        assert ids[:3]==r['candidates']
        m['more']=[offer(C,r,b)[0] for b in ids[3:]]
        m['mass16']=sums(m['offers']+m['more'])
        log('extension',h+1,m['document'],m['mass'][0],m['mass16'][0]);save()
    # Recompute the witnesses at additional temperatures. Only inspect the
    # already measured rows. Record the full normalizer for each alternative.
    best=[max(range(192),key=lambda j:d['runs'][j]['mass'][t]) for t in (0,1,2,3,4,5)]
    if extra>0:best.extend(max(order[:extra],key=lambda j:d['runs'][j]['mass16'][t]) for t in (0,1,2,3,4,5))
    for num in sorted(set(best)):
        C,r,ref=init(num);m=d['runs'][num];res=[]
        for row in (m['offers']+m.get('more',[]))[::-1]:
            ob,logits=offer(C,r,row['b'])
            assert ob['p']==row['p'] and ob['first']==row['first'] and ob['second']==row['second']
            q=rounded(logits,row['b']);n,lower=proof(q)
            assert n==m['size'] and lower<=row['p'][0]+1e-14
            res.append(dict(b=row['b'],upper_histogram=q,lower=lower,hash=ob['first']['hash']))
        d['proofs'].append(dict(i=num,document=r['document'],reversed=res))
        log('certificate',r['document'],sum(v['lower'] for v in res[-3:]),sum(v['lower'] for v in res))
    d['complete']=True;save();log('done')
if __name__=='__main__':go(*sys.argv[1:])
