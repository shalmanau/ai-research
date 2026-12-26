"""Replay a proposal under several pathwise guarantees, using identical candidate scores."""
from phrase_features import *
from phrase_math import HALF,backward,rank_cost,reward,schedule,score
from collections import defaultdict

@dataclass(frozen=True)
class Offer:
    source:str
    ledger:str='temper'
    policy:str='lookahead'
    delta:float=.003

def proposal(row,name):
    if name=='oracle':return row['gold'],row['reference']
    k=row['rules'].get(name,-1)
    if k<0:return None,None
    return row['proposals'][k],row['paths'][k]

def budget(row,plan):
    i=LEDGERS.index(plan.ledger)
    S,peak=(v[i] for v in row['ledger'][str(plan.delta)])
    return S,peak

def apply_offer(row,plan):
    # Choose the entire trajectory before viewing any gold continuation.
    word,branch=proposal(row,plan.source)
    S,peak=budget(row,plan)
    A=S+plan.delta
    costs=None
    floor,price=0.,0.
    if branch:
        path=branch['path']
        B=backward(path,plan.delta)
        floor=rank_cost(*path[0])
        price=B[0]
        if plan.policy=='static':
            need=[rank_cost(*u) for u in path]
            costs=need if max(need)<=plan.delta else None
        else:costs=schedule(path,A,plan.delta,plan.policy,B)
        if plan.policy in ('full','half','lookahead','guarantee'):
            assert (costs is not None)==(A>=price-1.e-11),(A,price,costs)
    # First use of the continuation. Its only purpose here is to score the chosen trajectory.
    actual=row['gold']
    native=row['reference']['origin']
    base=(native[:-1]==actual and bool(BOUND[native[-1]]))
    correct=bool(word==actual)
    hit=correct if costs is not None else base
    likelihood=-sum(math.log(x) for x,_,_ in row['reference']['path'][:-1])
    regret=0.;peak_move=0.;shock=0.;violation=0.
    prefix_delta=(row['length']-1)*plan.delta-S
    if branch:
        trail=word+[branch['boundary']]
        matches=[int(v==actual[i]) if i<len(actual) else -1 for i,v in enumerate(trail)]
        regret,peak_move,shock=score(path,costs,matches)
        if costs is not None:
            now=S
            for i,((x,m,old),charge,match) in enumerate(zip(path,costs,matches)):
                # Any possible mismatch at this position must leave a nonnegative balance.
                violation=max(violation,charge-now-plan.delta)
                if match<0:break
                change=reward(x,charge) if match else -charge
                now+=plan.delta+change
                peak=max(peak,plan.delta-now/(row['length']+i))
                if not match:break
    overall=prefix_delta+regret
    elapsed=row['length']-1+len(actual)
    assert violation<1.e-8 and peak<=plan.delta+1.e-8 and overall<=plan.delta*elapsed+1.e-8
    return dict(base=base,hit=hit,lost=base and not hit,gained=hit and not base,
              exists=word is not None,proposed=correct,
              accepted=costs is not None,accepted_true=correct and costs is not None,
              bad=costs is not None and not correct,
              first_possible=bool(branch and A>=floor),
              future_binds=bool(branch and price>floor+1.e-8),floor=price,available=A,
              native_nll=likelihood,query_delta=regret,immediate=costs[0] if costs is not None else 0.,
              path_nats=overall/elapsed,peak=peak,shock=shock,
              worst_violation=violation,largest=max(costs) if costs is not None else 0.)

def score_offer(rows,plan):
    values=[apply_offer(r,plan) for r in rows]
    return {k:np.asarray([v[k] for v in values]) for k in values[0]}

def describe(values):
    raw={k:float(v.mean()) for k,v in values.items()}
    for group,key in [('error','bad'),('correct','accepted_true')]:
        mask=values[key].astype(bool)
        for k in ('query_delta','shock','immediate','largest'):
            raw[group+'_'+k]=float(values[k][mask].mean()) if mask.any() else 0.
    raw.update(count=len(values['base']),maximum=float(values['peak'].max()),
               reach=float(values['accepted_true'].sum()/max(1,values['proposed'].sum())))
    return raw

def pilot_phrases():
    rows=collected('develop',21713)
    allrows=[]
    for source in ('base','oracle')+MODES:
        for ledger in LEDGERS:
            for policy in ('lookahead','half','full','greedy','guarantee'):
                choice=Offer(source,ledger,policy)
                scores=score_offer(rows,choice)
                rec={**asdict(choice),**describe(scores)}
                allrows.append(rec)
        group=[r for r in allrows if r['source']==source and r['policy']=='lookahead']
        print('source',source,'proposal',round(group[0]['proposed'],4),
              ' '.join(f"{r['ledger']} {r['hit']:.4f}" for r in group),flush=True)
    write_csv(PHRASE/'pilot.csv',allrows)
    for r in allrows:
        if r['ledger']=='temper' and r['source'] in ('mode','direct-mean','oracle'):
            print('price',r['source'],r['policy'],*[round(r[k],4) for k in
                ('hit','accepted','reach','future_binds','query_delta','error_shock','maximum')],flush=True)

if __name__=='__main__':pilot_phrases()
