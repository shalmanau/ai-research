"""BS. Write row indices for sensitivity checks, without storing prompt text or answer names."""
from check_bs_data import datasets,save,norm,Counter,re,defaultdict,load


if __name__=='__main__':
    data=datasets();a=data['countries'];b=data['counterfact-0']
    c=Counter(norm(x) for _,_,_,x in a)
    overlap={(norm(u),norm(y)) for _,u,_,y in a}&{(norm(u),norm(y)) for _,u,_,y in b}
    scripts=defaultdict(set)
    for _,_,p,y in b:scripts[p].add(y)
    tok=load('tok')
    first=lambda text:tok.encode(' '+text,add_special_tokens=False).ids[0]
    ambiguous=[q for q in scripts.values() if len(q)>1]
    assert len(ambiguous)==7 and all(len(set(map(first,q)))==len(q)==2 for q in ambiguous)
    print('conflicting exact prompts, distinct first IDs',len(ambiguous))
    groups=Counter();out=[]
    for panel,rows in data.items():
        stats=Counter()
        for i,(r,u,p,y) in enumerate(rows):
            seen=re.search(r'(?<!\w)'+re.escape(y)+r'(?!\w)',u,re.IGNORECASE)
            shared=(norm(u),norm(y)) in overlap
            issue=len(scripts[b[i][2]])>1 if panel!='countries' else False
            if issue:groups[r]+=1
            q=dict(shared=int(shared),copy=int(bool(seen)),conflict=int(issue),
                   alias=int(panel=='countries' and c[norm(y)]>1))
            stats.update(q)
            if any(q.values()):out.append(dict(panel=panel,row=i,**q))
            else:stats['clean']+=1
        print(panel,dict(stats))
    assert len(overlap)==5 and sum(k>1 for k in c.values())==2
    print('conflicting input relations in CounterFact',dict(groups))
    save('flags',out)
