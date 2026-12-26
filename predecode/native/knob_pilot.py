"""Match every candidate selection protocol on the same small development fragment."""
from knob_model import *
def selected(root):
    a=json.load(open(root/'choice.json'))
    b=json.load(open(root/'message-choice.json'))
    c=json.load(open(root/'noise-choice.json'))
    rows={'solo':a['single'],'dial':a['dual']['8'],'noise':c,**b}
    selections={k:as_edit(v) for k,v in rows.items()}
    for value in [-10.,-12.,-14.,-16.,-18.,-20.,-22.,-24.,-28.,-32.,-36.]:
        op=selections['dial'];selections['grid'+str(value)]=Edit(*op.address,op.before,bf(value))
    for value in [28.5,32.5,36.5,40.5,48.5,56.5]:
        op=selections['solo'];selections['gate'+str(value)]=Edit(*op.address,op.before,bf(value))
    return selections
if __name__=='__main__':
    t.set_num_threads(1)
    root=Path('reports/native/knob')
    dest=root.parent/'knob-extra';dest.mkdir(parents=True,exist_ok=True)
    ops=selected(root)
    (dest/'plan.json').write_text(json.dumps({k:v.summary() for k,v in ops.items()},indent=2))
    print('cases',list(ops),flush=True)
    pilot(list(ops.values()),dest,bs=6)
    for name,row in zip(ops,list(csv.DictReader(open(dest/'pilot8.csv')))[2:]):
        print(name,*[round(float(row[k]),5) for k in ('kl','nll','accuracy','agree')],flush=True)
