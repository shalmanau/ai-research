"""Exercise all prefix modes on a small IFM-shaped model including two simultaneous prompts."""
import prefix_cli as p
from first_slot import Rows
from ouro_stream import core,move,t
import numpy as np
@t.inference_mode()
def test():
    t.set_num_threads(1)
    net,_=core.tiny('ouro',t.float32)
    move(net,'cpu')
    net.embedding=Rows(net.embedding.bfloat16())
    p.vector=lambda tag,device:t.linspace(-2.,1.,net.D,device=device)
    p.bos_switch.DEFAULTS['ouro']=dict(row=0,column=1,old=float(net.embedding[0][1]),new=7.)
    ids=t.tensor([[112,7,24,3],[41,11,53,28],[41,11,53,77]])
    old=net.embedding[0].clone()
    class Char:
        def encode(self,text,add_special_tokens=False):return type('Entry',(),{'ids':list(map(int,text))})()
        def get_vocab_size(self):return 113
        def decode(self,ids,skip_special_tokens=False):return str(tuple(ids))
    for mode in p.ALL:
        r=p.Prefix('ouro',net,Char(),mode)
        if r.nslot:print(r.verify(ids))
        y=r.new(3,4).consume(ids)
        assert t.equal(y[1,:3],y[2,:3])
        v,w=r.complete('3564',3)
        q,k=r.complete('3564',3)
        assert t.equal(k,w) and q['ids']==v['ids'] and t.equal(old,net.embedding[0])
        if mode=='patch':
            u=t.tensor([[12,21,0,9],[17,33,18,4]])
            assert t.equal(r.net.embedding[u][1],net.embedding[u][1])
            assert r.net.embedding[u][0,2,1]==7.
            r.verify(u)
    print('all nine modes, cache replay on three prompts, repeated BOS, causality and unchanged base verified')
if __name__=='__main__':test()
