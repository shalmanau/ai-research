from within import *
def corr(A,B):
    a=center(A);b=center(B)
    return ((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())).item()
def merits(P,A,B,G,H):
    # All outputs are functions of the two monolingual matrices alone.
    i,j=linear_sum_assignment(-P)
    x=corr(A,B[np.ix_(j,j)])
    y=corr(G,H[np.ix_(j,j)])
    return np.array([x,y,.5*x+.5*y, np.min([x,y]),np.mean(P.max(1))])
def blend(X,Y):
    N,G,L,I=X;K,H,M,J=Y
    A,B=transform(N,'squared'),transform(K,'squared')
    desc=collections.OrderedDict([('lex',(G,H)),('sem',(A,B)),('mix',(G+A,H+B))])
    Ps=[];zs=[]
    for name,(u,v) in desc.items():
        P=blind(u,v,L,M)
        score=merits(P,A,B,G,H)
        print(name,round(assess(P,I,J),2),score.round(4),flush=True)
        Ps.append(P);zs.append(score[2])
    return Ps,zs
if __name__=='__main__':
    for l in ['ru','zh-CN']:
        print(l)
        blend(views(l),views('en'))
