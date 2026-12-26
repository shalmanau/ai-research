"""Derived contrasts for each pre-registered IFM panel. Run verify.py first."""
from verify import read,write,load,CK,Path,np
import sys
ROOT=Path(__file__).resolve().parent
def get(z,method,name,k):
    return z[(method,str(name),k)]
def main(folder):
    allcases=[];native_rows=[];channels=[];interaction=[];blocks=[];checks=[]
    for tag in CK:
        L=CK[tag][2][2];a,b=L-1,L+1
        status=load(folder/'status.json')[tag]
        if not status['ok']:continue
        for split in ('validation','test','news','validation_bos'):
            sub=folder/tag/split
            if not sub.is_dir():continue
            entries=read(sub/'summary.csv');checks0=load(sub/'checks.json')
            part={}
            for row in entries:
                with np.load(sub/row['piece'],allow_pickle=False) as f:
                    data=f['stats'][0].astype('d')
                part[row['method'],row['treatment'],int(row['k'])]=data
            n=len(data)
            data={key:x.mean(1)*np.array([100.,100.,1.,1.]) for key,x in part.items()}
            native=lambda k:get(data,'ref','native',k)
            full=native(L)
            init=dict(model=tag,split=split,n=n)
            checks.append(dict(**init,full_nll=checks0['nll'],shuffled=checks0['shuffled31_nll'],
                    current=checks0['current_token_nll'],uniform=checks0['uniform_nll'],
                    ce=checks0['max_ce_error'],pos0=max(checks0['pos0_trace_error']),
                    unfused=checks0.get('unfused_error',''),KV=checks0.get('outgoing_KV_relative_error',''),
                    native=checks0.get('outgoing_native_relative_error','')))
            for k in sorted([key[-1] for key in data if key[0]=='ref']):
                agree,accuracy,nll,kl=native(k).mean(0)
                native_rows.append(dict(**init,k=k,agree=agree,accuracy=accuracy,nll=nll,kl=kl,nll_excess=nll-full[:,2].mean()))
            for (method,label,k),x in data.items():
                ref=native(k)
                delta=(ref-x)*[-1.,-1.,1.,1.]
                mean=delta.mean(0)
                agree,accuracy,nll,kl=x.mean(0)
                allcases.append(dict(**init,k=k,method=method,treatment=label,
                    agree=agree,accuracy=accuracy,nll=nll,kl=kl,nll_excess=nll-full[:,2].mean(),
                    agree_gain=mean[0],top_gain=mean[1],nll_gain=mean[2],kl_gain=mean[3],
                    kl_fraction=mean[3]/ref[:,3].mean() if k!=L else '',
                    nll_wins=int((delta[:,2]>0).sum()),kl_wins=int((delta[:,3]>0).sum())))
            vectors={}
            for op in ('scale','second'):
                q=lambda v,j:get(data,op,v,j)
                y=(q(2.,a)-q(.5,a))-(q(2.,b)-q(.5,b))
                vectors[op]=y
            vectors['scale-minus-second']=vectors['scale']-vectors['second']
            for name,y in vectors.items():
                N=y[:,2]
                interaction.append(dict(**init,name=name,effect=N.mean(),lo=N.min(),hi=N.max(),
                                    positive=int((N>0).sum()),negative=int((N<0).sum()),kl=y[:,3].mean()))
            for r in (1,2):
                k=L-r
                h=get(data,'pre',r,k)
                ref=native(k)
                for i,(before,after) in enumerate(zip(ref,h)):
                    gain=before-after
                    blocks.append(dict(**init,k=k,r=r,index=i,nll_gain=gain[2],kl_gain=gain[3],top1_pp=-gain[1],
                        agree_pp=-gain[0],raw_nll=before[2],h_nll=after[2],full_nll=full[i,2]))
            if ('pre-channel','native',L-2) in data:
                k=L-2
                ch=lambda key:get(data,'pre-channel',key,k)
                n0,key,val,both=[ch(c) for c in ('native','K','V','KV')]
                for j,name in enumerate(('agree','top','nll','kl')):
                    sign= -1 if j<2 else 1
                    gain=lambda z:((n0[:,j]-z[:,j])*sign).mean()
                    total=gain(both);pk=gain(key);pv=gain(val)
                    channels.append(dict(**init,metric=name,K=pk,V=pv,total=total,synergy=total-pk-pv,
                         K_shapley=(total+pk-pv)*.5,V_shapley=(total+pv-pk)*.5,
                         raw_alias=n0[:,j].mean()-native(k)[:,j].mean(),
                         pre_alias=both[:,j].mean()-get(data,'pre',2,k)[:,j].mean()))
    for key,rows in [('cases',allcases),('reference',native_rows),('gates',channels),('interactions',interaction),
                     ('sequences',blocks),('checks',checks)]:
        print(key,len(rows));write(ROOT/f'ifm-{key}.csv',rows)
if __name__=='__main__':
    d=Path(sys.argv[1])
    if not (d/'status.json').is_file():d=d/'ifm_results'
    main(d)
