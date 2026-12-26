"""Reach the nested-length upper bound for any finite context cap, with either tie rule."""
from guard.cliff import cost,protected
from collections import defaultdict
import csv
def first_case(w,n,m):
    unit=(0,)*(w-1)+(1,3)
    y=unit*m;pre=unit*(1+n//len(unit))
    seq=pre+unit
    def ctx(j):return seq[len(pre)+j-n:len(pre)+j]
    # The first full occurrence of every interior context predicts token 2, always wrong.
    seen=set();a=[]
    for j in range(1,w):
        t=ctx(j)
        if t not in seen:
            seen.add(t);a.extend(t+(2,))
    a.extend(ctx(0)+unit+(2,)+pre)
    return tuple(a),y
def last_case(w,n,m):
    # Unique symbols make it easy to isolate the last occurrence of each history.
    seq=tuple(range(100,100+n+(w+1)*m))
    a=[];y=seq[n:]
    for j in range(len(y)):
        k=j%(w+1)
        correct=w+1 if k==0 else (1 if k==w else 0)
        a.extend(seq[j:j+n+correct]+(2,))
    return tuple(a)+seq[:n],y
def indexed(prompt,y,w,n,first,protected_mode=False):
    # Independent simulation using a rolling index. All required n-grams exist by construction.
    s=[];at={};j=0;ends=[];tail=None;paid=0;repairs=0
    def add(x):
        nonlocal j
        if j>=n:
            key=tuple(s[-n:])
            if not first or key not in at:at[key]=j
        s.append(x);j+=1
    for v in prompt:add(v)
    def prop(length):
        p=at[tuple(s[-n:])]
        return s[p:p+length]
    i=0
    while i<len(y):
        q=prop(w)
        if protected_mode:
            if tail is None:tail=prop(w-1)
            if paid==0 and q[:len(tail)]!=tail:q=tail;repairs+=1
            paid-=1
        b=i
        while i<len(y):
            x=y[i]
            if protected_mode:
                if tail is None:tail=prop(w-1)
                if i+1==len(y) or not tail or x!=tail[0]:
                    tail=None;paid+=1
                else:tail=tail[1:]
            add(x);i+=1
            if i-b>len(q) or x!=q[i-b-1]:break
        assert paid>=0 or not protected_mode
        ends.append(i)
    return ends
def main():
    report=[]
    for first in (True,False):
        for w in (3,4,8,10,16,24,32,64):
            for n in (1,2,3,4,8,16,32,64,127):
                m=12
                x,y=(first_case if first else last_case)(w,n,m)
                a=indexed(x,y,w,n,first);b=indexed(x,y,w+1,n,first);c=indexed(x,y,w+1,n,first,True)
                assert [len(v) for v in (a,b,c)]==[m,1+w*(m-1),m]
                check=w<=8 and n<=8
                if check:
                    assert a==cost(x,y,w,n,first) and b==cost(x,y,w+1,n,first)
                    assert protected(x,y,w,n,first)[:2]==(c,a)
                report.append(dict(first=int(first),w=w,cap=n,rows=m,prompt=len(x),tokens=len(y),
                  symbols=len(set(x+y)),base=len(a),wide=len(b),safe=len(c),checked=int(check)))
    with open('results/cb-all-caps.csv','w') as stream:
        writer=csv.DictWriter(stream,fieldnames=report[0]);writer.writeheader();writer.writerows(report)
    print('cases',len(report),'independent_replays',sum(x['checked'] for x in report))
if __name__=='__main__':main()
