"""Small transfer matrix on development splits. No training here."""
from experiments import *
def results_for(tag,split='dev'):
    r=root(tag)
    have=Path(r)/(tag+'-'+split+'.npy')
    if not have.exists():return
    keys={'raw-att':loc('raw','att'),'raw-last':loc('raw','last'),'sm-few-att':'results/small-att.pt','sm-few-last':'results/small-last.pt','sm-few-lm':'results/small-lm.pt'}
    keys.update({source+'-'+mode:loc(source,mode) for mode in ('att','attplus','lmplus') for source in ['tiny','q05','sm'] if Path(loc(source,mode)).exists()})
    return evaluate_run(r,tag,split,{k:v for k,v in keys.items() if Path(v).exists() and (np.load(have,mmap_mode='r').shape[1]>=74 or not k.endswith('plus'))},base=base_root(tag),save=False)
if __name__=='__main__':
    base_eval(sys.argv[1:])
    for tag in sys.argv[1:]:results_for(tag)
