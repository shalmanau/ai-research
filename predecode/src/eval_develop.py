from experiments import *
if __name__=='__main__':
    models=[z for z in sys.argv[1:] if (Path(root(z))/(z+'-dev.npy')).exists()]
    base_eval(models)
    for tag in models:
        nets={'sm-few-att':'results/small-att.pt','sm-few-last':'results/small-last.pt','sm-few-lm':'results/small-lm.pt'}
        evaluate_run(root(tag),tag,'dev',nets,base=base_root(tag),save=False)
    for tag in models:
        for mode in ('att','last','lmplus','mean'):
            if mode=='lmplus' and tag in ['q05','sm']:continue
            collect(models,tag,mode,verbose=1)
