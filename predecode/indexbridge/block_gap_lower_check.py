"""Finite combinatorial checks of the orbit construction from block_gap_lower.md."""
from itertools import product
from math import prod, log2
from pathlib import Path
import json
from block_gap_check import deb,pi,omega
from block_gap import ceil_log2,gap_weight,omega as actual_omega


def canonical(a):
    return min(a[j:]+a[:j] for j in range(len(a)))


def words(h):
    return product((0,1), repeat=h)


def classes(h):
    return sorted(set(map(canonical,words(h))))


def layout(codes,w):
    bits=deb(w)[:1<<w]
    width=len(codes)+1
    lengths=tuple(map(len,codes))+(len(bits),)
    axes=tuple(codes)+(bits,)
    seen=set()
    offsets={}
    out=[]
    turns=0
    for start in product(*(range(n) for n in lengths)):
        if start in seen: continue
        turns+=1
        entry=len(out)
        cur=start
        while cur not in seen:
            seen.add(cur)
            offsets[cur]=len(out)
            out.extend(ax[i] for ax,i in zip(axes,cur))
            cur=tuple((a+1)%b for a,b in zip(cur,lengths))
        assert cur==start and len(out)-entry>=width*(1<<w)
        out.extend(out[entry:entry+width*(w-1)])
    assert len(offsets)==prod(lengths)
    assert turns<=prod(lengths[:-1])
    assert len(out)<=2*width*prod(lengths)
    checked=0
    for phase,p in offsets.items():
        window=out[p:p+w*width]
        assert len(window)==w*width
        for i,C in enumerate(axes):
            expected=tuple(C[(phase[i]+j)%len(C)] for j in range(w))
            assert tuple(window[i::width])==expected
            checked+=1
    return tuple(out),turns,checked


def check_small_orbits():
    rows=[]
    for codes,w in [(((0,1),(0,1,1,0)),5),(((1,1,0),(0,1,1,1,0,0)),6),
                    (((1,0),(0,0,1,1),(1,1,1,0,0,0)),7),(((1,0,0),(1,0,1,0,1)),6)]:
        out,n,m=layout(codes,w)
        rows.append(dict(periods=list(map(len,codes)),w=w,turns=n,bits=len(out),all_checks=m))
    return rows


def adversarial_game():
    h=3
    code=classes(h)
    assert len(code)==4
    idx={v:k for k,v in enumerate(code,7)}
    src=[0]*(1<<(max(idx.values())+1))
    w_for={}
    for c,k in idx.items():
        w=k-ceil_log2(4*h)
        assert w>=h
        out,_,_=layout((c,),w)
        assert len(out)<=1<<k
        src[1<<k:(1<<k)+len(out)]=out
        w_for[k]=w
    t=tuple(src)
    algs={
        'constant_zero':lambda y:0,
        'constant_one':lambda y:1,
        'copy_original':lambda y:t[len(y)],
        'repeat_last':lambda y:y[-1] if y else 0,
        'suffix_majority':lambda y:int(sum(t[p+len(y)]*2-1 for p in range(len(t)-len(y))
                                          if t[p:p+len(y)]==y)>0),
        'index_weighted':lambda y:int(sum((t[p+len(y)]*2-1)/(p+1)**1.1 for p in range(len(t)-len(y))
                                          if t[p:p+len(y)]==y)>0),
    }
    out=[]
    for name,predict in algs.items():
        y=()
        for _ in range(2*h):
            y+=(1-predict(y),)
        k=idx[canonical(y[::2])]
        w=w_for[k]
        while len(y)<2*w:
            y+=(y[len(y)-2*h],)
            y+=(1-predict(y),)
        b=next(i for i in range(1<<k,1<<(k+1)) if t[i:i+len(y)]==y)
        stream=t[b:b+len(y)]
        wrong=sum(predict(stream[:i])!=a for i,a in enumerate(stream))
        assert wrong>=w+h
        out.append(dict(rule=name,b=b,k=k,w=w,source_length=len(t),
                        target_length=len(stream),required=w+h,observed=wrong))
    return out


def masses():
    total=0
    prev=None
    for k in range(512):
        b=1<<k
        w=pi(b)
        assert w==gap_weight(b)==gap_weight(2*b-1)
        assert actual_omega(b)==omega(b)==omega(2*b-1)
        assert 1/w <= (b+2)**3
        assert -log2(w) <= omega(b)+log2(128/3)+1e-10
        if prev is not None:
            assert w<=prev and 8*w>=prev
        prev=w
        total+=w*b
    assert 0<total<1
    return dict(binary_buckets=512,mass=float(total))


if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    counts=[len(classes(h)) for h in range(1,13)]
    assert counts==[2,3,4,6,8,14,20,36,60,108,188,352]
    for h in range(16,257):
        assert 2*(1<<h)>=h*(1<<(h//2+1))
        assert 12*(1<<h)*(h+1)<8*(1<<(h+1))*h
    out=dict(necklace_counts=counts,orbits=check_small_orbits(),game=adversarial_game(),
             weights=masses())
    print(out)
    Path('block_gap_lower_check.json').write_text(json.dumps(out,indent=2)+'\n')
