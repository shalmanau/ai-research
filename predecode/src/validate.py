import os
os.environ['USE_TF']='0'
from runs.pilot import *
from transformers import AutoModelForCausalLM
@t.inference_mode()
def verify(tag):
    model=Decoder(tag,'cpu')
    modelref=AutoModelForCausalLM.from_pretrained('cache/'+MODELS[tag][0].split('/')[1],local_files_only=True,dtype=t.float32,attn_implementation='eager').eval()
    examples=[dict(context='Iceland is in the north.',question='Where is Iceland?',id='1'),dict(context='Bob was born in London in 1984.',question='Where was Bob born?',id='2')]
    batch=[encode(model,r) for r in examples]
    ids,ix=pad(batch,'cpu')
    logit,kv,f=model.step(ids,ix)
    mask=t.arange(ids.shape[1])[None]<=ix[:,4,None]
    ref=modelref(input_ids=ids,attention_mask=mask,output_attentions=True)
    rm=ref.logits[t.arange(2),ix[:,4]]
    print(tag,'prefill abs err',(logit-rm).abs().max().item(),(logit.argmax(1)==rm.argmax(1)).tolist())
    assert (logit-rm).abs().max()<.03
    for i in range(2):
        a,b,_,_,e=ix[i]
        p=t.cat([x[i,:,e,a:b] for x in ref.attentions[-(model.L//4):]],0)
        mean=(p/p.sum(1,keepdim=True)).mean(0).sqrt()
        print('context feature error',(mean-f[i,a:b,66]).abs().max().item())
        assert (mean-f[i,a:b,66]).abs().max()<.001
    nxt=logit.argmax(1,keepdim=True)
    mask=F.pad(mask,(0,1),value=True)
    res,_,_=model.step(nxt,ix,False,(kv,mask,ix[:,4]+1))
    ref2=modelref(input_ids=t.cat([ids,nxt],1),attention_mask=mask,position_ids=(mask.long().cumsum(1)-1))
    diff=(ref2.logits[:,-1]-res).abs().max().item()
    print('decode abs err',diff)
    assert diff<.03
if __name__=='__main__':
    for tag in ['q05','sm']:verify(tag)
