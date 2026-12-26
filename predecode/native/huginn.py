"""IFM's shared recurrent core on full causal segments with no prefix cache.
Architecture and deterministic initialization follow xllm-loop, paper part 2.
Different from a teacher-forced continuation conditioned on a terminal KV prefix.
"""
from stories import *
SOURCES['ifmpln']=('IFM/LoopedLM-P2-huginn-s-fixed-pln5','c581f369846e74b40072cae77ef19fa51437dfa7')
def initialize(B,T,D,dev,seed=42,first=0):
    # Reproduce xllm's float32 inverse-CDF transformation. Never use text in the phase.
    pos=t.arange(T,dtype=t.float32,device=dev)[None,:,None]
    channel=t.arange(D,dtype=t.float32,device=dev)[None,None,:]
    prime=16777213
    uid=t.arange(first,first+B,device=dev)
    phase=((uid%prime*104729+seed%prime*130363)%prime).float()*(2*math.pi/prime)
    z=(channel*.013579+pos*.021713+phase[:,None,None]+.123457).sin()*43758.5453123
    return ((z-z.floor()).clamp(1.e-6,1.-1.e-6)*2.-1.).erfinv()*(math.sqrt(2)/math.sqrt(D))
class Huginn(Stories):
    D=1536;d=64;L=5;lead=1;core=2;tail=1;eps=1.e-6
    def __init__(self,dev='cpu',dtype=t.float32,tag='ifm'):
        self.tag=tag;self.dev=dev;self.dtype=dtype
        self.tok=Tokenizer.from_file(str(get(tag,'tokenizer/tokenizer.json')))
        cfg=json.loads(get(tag,'config.json').read_text())['model']
        assert cfg['huginn_input_injection']=='diagonal' and cfg['rmsnorm_eps']==self.eps
        assert cfg['rope_base']==1e6 and not cfg['qknorm'] and not cfg['scale_emb']
        assert cfg['huginn_recurrent_layers']==2 and cfg['huginn_prelude_layers']==cfg['huginn_coda_layers']==1
        self.w=weights(tag,'model-00001-of-00001.safetensors',dev,dtype)
        self.E=self.w['embed.weight'];self.head=self.w['output.output.weight']
        self.cs,self.sn=phases(self.d,cfg['rope_base'],4096,dev)
        self.tau=F.softplus(self.w['input_injection.dt_bias'].float())
        self.eta=(-self.tau*self.w['input_injection.A_log'].float().exp()).exp()
        self.start=0
    def norm(self,x,name):
        return F.rms_norm(x.float(),(x.shape[-1],),1.+self.w[name+'.weight'],self.eps)
    def branch(self,x,i,b):
        s='layers.'+str(i)+'.'
        if b==0:
            s+='attention.'
            y=self.norm(x,s+'norm')
            q,k,v=[self.linear(y,s+'w'+c) for c in 'qkv']
            return self.linear(att(q,k,v,self.cs,self.sn,self.d,adjacent=True),s+'wo').float()
        s+='nffn.'
        y=self.norm(x,s+'norm')
        u=F.silu(self.linear(y,s+'fc1'))*self.linear(y,s+'fc3')
        return self.linear(u,s+'fc2').float()
    def group(self,x,i):
        x=x+self.branch(x,i,0)
        return x+self.branch(x,i,1)
    def enter(self,ids):
        a=self.group(self.E[ids].float(),0)
        return initialize(*a.shape,self.dev,first=self.start),self.linear(a,'input_injection.input_adapter').float()*self.tau
    def step(self,h,anchor,i):
        return self.group(self.group(h*self.eta+anchor,1),2)
    def exit(self,x):
        return self.norm(self.group(x,3),'output.final_norm')
