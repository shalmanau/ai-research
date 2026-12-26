"""Global fixed-wiring objective bounds. No interventions are used to select the solution."""
from adapter import *
from certify import *
def langtest(tag,k,lang,d,seed,n):
    x=preproc(get(tag,'wiki',k,n))
    y=preproc(get(tag,lang,k,n))
    A,B,source,target,perm,q=make_pair(x,y,d,seed)
    t0=time.monotonic()
    pi,_=align(A,B)
    U=next(U for name,U in solveframes(A,permute(B,pi),source,
        (None,)+tuple(z[pi] for z in target[1:]),controls=False) if name=='polar')
    pi,U=refine(A,B,source,target,pi,U)
    print(tag,lang,'start check',time.monotonic()-t0,flush=True)
    opt,records=check_fields(A,B,source,target,pi,U)
    data=[]
    for z,rec in zip([U,opt],records):
        row=dict(model=tag,layer=k,src='wiki',target=lang,dim=d,seed=seed,blocks=n,**metrics(pi,z,perm,q),**rec)
        data.append(row);print(row,'sec',time.monotonic()-t0,flush=True)
    return data
def main(tag,k):
    rows=[]
    for lang in ('news','sber'):
        rows.extend(langtest(tag,k,lang,4,713424,48))
        with open('results/certify-'+tag+'.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
