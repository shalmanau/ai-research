"""Dense all-but-self prediction through fixed permutations and position-wise learned blocks."""
class ShiftBlock(nn.Module):
    def __init__(self,width,hidden,offsets):
        super().__init__()
        self.offsets=offsets
        self.ln=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,hidden),nn.GELU(),nn.Linear(hidden,width))
        assert width%len(offsets)==0
    def forward(self,x):
        z=t.cat([q.roll(s,1) if s else q for q,s in zip(x.chunk(len(self.offsets),dim=-1),self.offsets)],dim=-1)
        return z+self.ff(self.ln(z))
def verify_support(n,plan):
    support={0}
    hist=[]
    for S in plan:
        support={(a+b)%n for a in support for b in S}
        hist.append(len(support))
    assert support==set(range(n-1)),(support,plan)
    return hist
def plan_for(n,m):
    if n==66:
        schedules={'binary':[1,2,4,8,16,32,1],
                   'reverse':[1,32,16,8,4,2,1],
                   'paired':[1,1,2,4,8,16,32],
                   'zigzag':[1,32,2,16,4,8,1]}
        if m in schedules:return [(0,v) for v in schedules[m]]
        if m=='four':return [(0,1,2,3),(0,4,8,12),(0,16,32,48),(0,1)]
        if m=='eight':return [tuple(range(8)),tuple(range(0,64,8)),(0,1)]
    if n==65 and m=='binary':return [(0,2**i) for i in range(6)]
    if n==257 and m=='binary':return [(0,2**i) for i in range(8)]
    raise ValueError((n,m))
class ShiftLM(nn.Module):
    def __init__(self,mode,N=66,V=4096,D=96,H=4,L=4):
        super().__init__()
        self.mode=mode;self.N=N;self.V=V;self.D=D
        plan=plan_for(N,mode)
        hist=verify_support(N,plan)
        hidden=round((L*6*D/len(plan))/16)*16
        print('plan',mode,plan,hist,'hidden',hidden,flush=True)
        self.embedding=nn.Embedding(V,D)
        self.layers=nn.ModuleList(ShiftBlock(D,hidden,S) for S in plan)
        self.norm=nn.LayerNorm(D)
        self.apply(lambda m: RingLM.init(self,m))
        with t.no_grad():
            for mod in self.layers:mod.ff[-1].weight.div_(math.sqrt(2*len(plan)))
    def encode(self,x):
        for block in self.layers:x=block(x)
        return self.norm(x.roll(1,1))
    def forward(self,ids,ix=None):
        h=self.encode(self.embedding(ids))
        if ix is not None:h=h.reshape(-1,self.D)[ix]
        return F.linear(h,self.embedding.weight)
def build_net(kind,**kwargs):
    cls=RingLM if kind in ('mlm','plain','ring','bi','causal') else ShiftLM
    return cls(kind,**kwargs)
