"""Control against two independently scheduled replays for stored answers. No model loads."""
import random,csv,struct
from guard.run_edits import ROOT,prepare,Advisor,audit,ARMS,WIDTH,decode,np
class Mock:
    eos=frozenset()
    def __init__(self,y):
        self.target=y;self.offset=0
    def predict(self,words,t0):
        assert self.offset==t0
        assert words[0]==(self.target[t0-1] if t0 else 0)
        # Discard everything after the first error. Those speculative positions
        # are not on the realized suffix and may legitimately return anything.
        answer=[]
        for i in range(len(words)):
            a=self.target[self.offset];self.offset+=1;answer.append(a)
            if i+1==len(words) or a!=words[i+1]:break
        return answer+[262144]*(len(words)-len(answer))
def check(name,adv,n=120):
    base=ROOT/(name+'-held')
    store={}
    with base.with_suffix('.bin').open('rb') as f:
        while tag:=f.read(20):
            _,a,b,i=struct.unpack('<IIIQ',tag)
            buf=f.read(4*(a+b));assert len(buf)==4*(a+b)
            store[i]=(a,buf)
    chosen=sorted(random.Random(939021).sample(list(store),n))
    samples={i:{} for i in chosen}
    for r in csv.DictReader(open(str(base)+'.csv')):
        k=int(r['id'])
        if k in samples:samples[k][r['method']]=int(r['c16'])
    forced={}
    for r in csv.DictReader(open(str(base)+'-route.csv')):
        i=int(r['id'])
        if i not in samples:continue
        samples[i]['free_'+r['method']]=int(r['c16'])
        samples[i]['paid_'+r['method']]=int(r['g16'])
        if r['method']=='learn2':forced[i]=int(r['f16'])
    cost=tokens=bounds=0
    for i in chosen:
        length,blob=store[i];buf=np.frombuffer(blob,'<u4').tolist()
        x=buf[:length];y=buf[length:]
        for m in ARMS:
            r,response=decode(Mock(y),adv,m,[0],x,len(y))
            assert response==y
            need=len(y) if m=='single' else samples[i][m]
            assert r['calls']==need,(name,i,m,r['calls'],need)
            if m=='paid_learn2':assert r['forced']==forced[i]
            cost+=1
            if m in ('strict','paid_learn2'):
                audit(x,r,response)
                bounds+=len(y)
        tokens+=len(y)
    print(name,n,'tapes',tokens,'tokens',cost,'exact path counts',bounds,'certified prefixes',flush=True)
if __name__=='__main__':
    a=Advisor(prepare())
    try:
        for name in ('cie','hef'):check(name,a)
    finally:a.close()
