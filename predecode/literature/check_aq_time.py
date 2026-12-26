"""Descriptive early-to-late contrasts within the same eight PG19 books. No model required."""
from summarize_aq_paths import load,HERE
import numpy as np
from check_au_interaction import mixed

pos,z=load('pg')
assert z.shape==(8,9,128,4)
draw=np.random.default_rng(58230).multinomial(8,[1./8]*8,size=20000)/8

def summary(ix):
    a=pos<127 if not ix else pos>=1024
    m=a[0].sum()
    assert np.all(a.sum(1)==m)
    x=z.transpose(0,2,1,3)[a].reshape(len(pos),m,9,4)
    k,n=x[:,:,[0,6,1,7],:2].transpose(3,2,0,1)
    t=x[:,:,8,1]
    den=-np.expm1(-t)
    use=den>=.01
    b=abs(mixed(k-n))/den
    v=draw@use.sum(1)
    base=k.mean(2)
    gain=(base[0]-base[3])@draw.T
    result=dict(log2=(draw@((b>np.log(2))&use).sum(1))/v,phi=(1+(base[2]-base[1])@draw.T/gain)/2,
             interacting=(-mixed(base))@draw.T/gain,gain=gain)
    single=(1+(base[2]-base[1])/(base[0]-base[3]))/2
    print('late' if ix else 'early','n',m,'per book count',use.sum(1),'b>log(2)',((b>np.log(2))&use).sum(1),
        'phi',np.round(single,4))
    return result

a=summary(0);b=summary(1)
for key in a:
    diff=b[key]-a[key]
    print(key,'late-early bootstrap mean',round(diff.mean(),5),'CI',np.quantile(diff,[.025,.975]))
