"""Small independent checks. Verify directions/session labels with a manufactured tokenizer."""
from wordchoice import *
class ToyTokens:
    parts=[' A','lice',' Mic','hael',' cat',' car',' and',' phone',',',' I',' blue',' !','phone',' Amy']
    def decode(self,ids,skip_special_tokens=False):
        assert len(ids)==1
        return self.parts[ids[0]]
class Small:
    dev='cpu';tok=ToyTokens()
    def __init__(self):
        self.head=t.randn(len(self.tok.parts),32,dtype=t.float32)
        self.w=t.randn(32)
    def unembed(self,h):return F.linear(h,self.head)
    def exit(self,h):return F.rms_norm(h,(32,),self.w,1.e-5)
@t.inference_mode()
def test():
    t.set_num_threads(1);t.manual_seed(72915)
    n=Small()
    prior=[[0,1,4,8,2,3,7,10,9,13],[9,9,6,9],[4,2,3,7,6,2],[5],[6,0,1,0,9,0,1],[9,7,12,10,8,9,7]]
    reader=History(n.tok)
    assert reader.parse(prior[0])[:2]==[{4,7,10,9},{0,2}]
    assert reader.parse(prior[1])[:2]==[{6,9},set()]
    assert reader.parse(prior[2])[2]=={3}
    assert reader.parse(prior[3])[:4]==[set()]*4
    assert reader.parse(prior[4])[:2]==[{6,9},{0}]
    h={k:t.randn(len(prior),32) for k in [1,6,7,8,9,10]}
    masks=reader.masks(prior,n.dev)
    arms=dict(rules(n,h,masks))
    delta=arms['extrap9']-arms['full']
    adj=delta-delta.mean(1,keepdim=True)
    expect=arms['full'].clone();expect[masks['whole']]+=adj[masks['whole']]
    stem=arms['extrap9'].clone();stem[masks['stem']]-=adj[masks['stem']]
    t.testing.assert_close(expect,arms['whole'],atol=5.e-6,rtol=1.e-6)
    t.testing.assert_close(stem,arms['stem'],atol=5.e-6,rtol=1.e-6)
    lp=lambda key:arms[key].double().log_softmax(1)
    t.testing.assert_close(lp('whole-mass')+lp('whole-inside'),lp('full')+lp('whole'),rtol=2.e-5,atol=2.e-5)
    t.testing.assert_close(lp('stem-mass')+lp('stem-inside'),lp('extrap9')+lp('stem'),rtol=2.e-5,atol=2.e-5)
    for k,target,ref in [('whole','whole-inside','full'),('stem','stem-inside','extrap9')]:
        for i in range(len(prior)):
            pairs=masks[k];ix=pairs[1][pairs[0]==i]
            t.testing.assert_close(lp(target)[i,ix].exp().sum(),lp(ref)[i,ix].exp().sum(),atol=1.e-6,rtol=1.e-5)
    different=t.arange(len(prior))
    a,y=score(rules(n,h,masks),different)
    b,z=score(rules(n,h,masks),different+1)
    assert a==b==list(arms) and t.equal(y[:,:,2:],z[:,:,2:])
    for i,name in enumerate(a):
        u=arms[name]
        assert t.equal(y[i,:,4].long(),u.argmax(1)) and (u.isfinite().all())
        t.testing.assert_close(y[i,:,0],u.logsumexp(1)-u[t.arange(len(prior)),different])
        if name!='shuffle':
            for j in range(len(prior)):
                piece=reader.masks([prior[j]],n.dev)
                s=dict(rules(n,{k:v[j:j+1] for k,v in h.items()},piece))[name]
                t.testing.assert_close(s[0],u[j],rtol=2.e-5,atol=1.e-5)
    print(len(a),'policies, prefix address, full versus sparse correction, label independence, order independence excluding shuffle passed')
if __name__=='__main__':test()
