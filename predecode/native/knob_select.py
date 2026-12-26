"""Selection from a fully recorded autonomous grid. No messages from positions 1 and later."""
from knob_batch import *
def winners(root='reports/native/knob'):
    table=list(csv.DictReader(open(Path(root)/'scan.csv')))
    assert len(table)==586 and len({as_edit(r) for r in table})==586
    assert float(table[0]['before'])==float(table[0]['after'])
    loc=collections.defaultdict(list)
    for r in table[1:]:loc[as_edit(r).address].append(r)
    assert len(loc)==39 and set(map(len,loc.values()))=={15}
    best=lambda rs,k:min(rs,key=lambda r:float(r['s'+str(k)]))
    def ratio(adr,k):
        key='s'+str(k)
        return float(best(loc[adr],k)[key])/float(table[0][key])
    independent=best(table,8)
    # Explore a single bidirectional dial. Ties are settled by original candidate order.
    dual=min(loc,key=lambda adr:(ratio(adr,8)+ratio(adr,12)))
    both={str(k):as_edit(best(loc[dual],k)).summary() for k in (7,8,9,11,12)}
    both['10']={**both['8'],'after':both['8']['before']}
    addresses=list(choose(table,k=8,n=12))
    assert addresses[0]==as_edit(independent)
    assert both['8']['after']!=both['12']['after']
    return dict(training_ids=source_ids(4).tolist(),loss=independent['s8'],single=as_edit(independent).summary(),dual=both,
                candidates=[a.summary() for a in addresses],dual_scores=[ratio(dual,k) for k in (7,8,9,11,12)])
if __name__=='__main__':
    out=winners();print(json.dumps(out,indent=2))
    Path('reports/native/knob/choice.json').write_text(json.dumps(out,indent=2)+'\n')
