"""Small CPU reader for one exported checkpoint. Only PyTorch is needed."""
import torch as torch
from torch.nn import functional as F

def load(path):
    model=torch.load(path,map_location='cpu',weights_only=True)
    assert model['format']==1 and 2<=model['depth']<=8
    return model

def radius(model):
    return 1<<(model['depth']-1)

@torch.inference_mode()
def logits(model,tokens):
    """Integer byte tensor [batch, length]. Return logits for all centers with full context."""
    R=radius(model)
    if tokens.ndim!=2 or tokens.shape[1]<=2*R:raise ValueError(f'Need more than {2*R} bytes per row')
    n=tokens.shape[1]-2*R
    w=model['weights']
    def norm(x,name):return F.layer_norm(x,(64,),w[name+'.weight'],w[name+'.bias'])
    def project(x,name):return F.linear(x,w[name+'.weight'],w[name+'.bias'])
    def block(z,last=False):
        g=F.gelu(project(norm(z,'blocks.0.0'),'blocks.0.1'))
        W=w['blocks.0.3.weight'];b=w['blocks.0.3.bias']
        if last:
            W=w.get('last.weight',W)
            b=w.get('last.bias',b)
        return z+F.linear(g,W,b)
    h=F.embedding(tokens.long(),w['embed.weight'])
    for j in range(model['depth']-1):
        gap=1<<j
        z=torch.cat((h[:,gap:,:32],h[:,:-gap,32:]),-1)
        h=block(z,last=(2*gap==R))
    p=torch.cat((h[:,:n,:32],h[:,R+1:,32:]),-1)
    return project(norm(block(p),'norm'),'head')

if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    model=load(sys.argv[1])
    raw=sys.stdin.buffer.read()
    token=torch.tensor(list(raw),dtype=torch.long)[None]
    pred=logits(model,token).argmax(-1)[0].tolist()
    sys.stdout.buffer.write(bytes(pred))
