from dataset import *
import collections,string,dataclasses,functools
@dataclasses.dataclass
class Case:
    uid:str
    source:str
    reference:str
    index:int
    kind:str
    full:bool
    @property
    def before(self):return self.source.split()[self.index]
    @property
    def after(self):return self.reference.split()[self.index]
    @property
    def span(self):
        words=self.source.split()
        l=sum(len(z)+1 for z in words[:self.index])
        return (l,l+len(words[self.index]))
    def word(self):
        return Case(self.uid,self.before,self.after,0,self.kind,False)
def kind(a,b):
    if len(a)==len(b):
        dx=[i for i in range(len(a)) if a[i]!=b[i]]
        if len(dx)==1:return 'sub'
        if len(dx)==2 and dx[1]==dx[0]+1:
            i=dx[0]
            if a[i]==b[i+1] and a[i+1]==b[i]:return 'swap'
    if len(a)==len(b)+1 and any(a[:i]+a[i+1:]==b for i in range(len(a))):return 'del'
    if len(b)==len(a)+1 and any(b[:i]+b[i+1:]==a for i in range(len(b))):return 'ins'
def make(a,b,uid,full):
    x=plain(a);y=plain(b);u=x.split();v=y.split()
    if not u or len(u)!=len(v):return
    diff=[i for i,(l,r) in enumerate(zip(u,v)) if l!=r]
    if len(diff)!=1:return
    i=diff[0];k=kind(u[i],v[i])
    if not k:return
    return Case(str(uid),x,y,i,k,full)
def learner(split):
    db='bea2019' if split=='bea' else 'fce'
    name='wi+locness/m2/ABCN.dev.gold.bea19.m2' if db=='bea2019' else 'fce/m2/fce.'+split.split('-')[1]+'.gold.bea19.m2'
    with tarfile.open(get(db),'r:gz') as f:
        rows=f.extractfile(name).read().decode().strip().split('\n\n')
    for j,row in enumerate(rows):
        lines=row.strip().splitlines()
        if not lines or not lines[0].startswith('S '):continue
        txt=lines[0][2:].split()
        ann=[a for a in lines[1:] if '|||R:SPELL|||' in a and a.endswith('|||0')]
        for m,v in enumerate(ann):
            spans,what,fixed,*rest=v.split('|||')
            l,r=map(int,spans[2:].split())
            if r-l!=1 or not re.fullmatch('[a-zA-Z]+',fixed) or not re.fullmatch('[a-zA-Z]+',txt[l]):continue
            yield make(' '.join(txt),' '.join(txt[:l]+[fixed]+txt[r:]),str(j)+'-'+str(m),len(ann)==1)
def words(split):
    answer=''
    for i,line in enumerate(get(split).read_text(encoding='latin-1').splitlines()):
        line=line.strip()
        if line.startswith('$'):answer=line[1:]
        elif line and answer and re.fullmatch('[a-zA-Z]+',answer) and re.fullmatch('[a-zA-Z]+',line):
            yield make(line,answer,i,False)
def github():
    words=set('a an of that and if the as at does be by is has to for this in with should when was which are can it or from on will about while'.split())
    seen=set()
    f=pq.ParquetFile(get('github.parquet'))
    for batch in f.iter_batches(batch_size=2048):
        for r in batch.to_pylist():
            x,y=r['text'],r['correction']
            if not x or not y or len(x)>240 or len(x)<8:continue
            if re.search(r'[^A-Za-z \t.,!?;:\(\)\x27\x22\-]',x+y):continue
            if '://' in x or '<' in x:continue
            ss=plain(x)
            v=ss.split()
            if not 3<=len(v)<=40 or not set(v).intersection(words):continue
            if ss in seen:continue
            uid=hashlib.sha256(ss.encode()).hexdigest()[:20]
            a=make(x,y,uid,True)
            if a is not None:
                seen.add(ss);yield a
@functools.lru_cache(maxsize=1)
def gh():
    f=cache/'ghedits.json.gz'
    if f.exists():return [Case(**d) for d in json.load(gzip.open(f))]
    a=sorted(github(),key=lambda x:x.uid)
    with gzip.open(f,'wt') as handle:json.dump([dataclasses.asdict(d) for d in a],handle)
    return a
@functools.lru_cache(maxsize=20)
def cases(split):
    if split.startswith('gh'):
        return gh()[:1000] if split=='ghdev' else gh()[1000:6000]
    elif split in ('wiki','aspell'):s=words(split)
    else:s=learner(split)
    return [x for x in s if x is not None]
if __name__=='__main__':
    for s in ['fce-train','fce-dev','fce-test','bea','aspell','wiki','ghdev','ghtest']:
        d=cases(s)
        print(s,len(d),sum(r.full for r in d),collections.Counter(r.kind for r in d),len(set(r.before for r in d)),flush=True)
    print('github all',len(gh()))
