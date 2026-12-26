from static_eval import *
def configurations(codes):
    variants={'base':weights(codes,'unchanged','mean',1.)}
    for center,si,so,tag in [('top',1.,1.,'top'),('top',1.5,1.5,'wide'),('top',1.5,.75,'asym'),('mean',1.5,.75,'mean')]:
        for kind in ('pca','shift','source_eig','sum_eig'):
            wi=weights(codes,kind,center,si)[0]
            wo=weights(codes,kind,center,so)[1]
            variants[tag+'-'+kind]=wi,wo
    for kind in ('freqswap','recenter','topresid','scale'):
        variants[kind]=reset_rows(codes,kind,'top',1.5)
    for kind in ('wrong_eig','scrambled_eig','source_eig_cross','random'):
        variants[kind]=weights(codes,kind,'top',1.5)
    variants['source-input-only']=weights(codes,'source_eig','top',1.5,'out')
    variants['source-output-only']=weights(codes,'source_eig','top',1.5,'in')
    return variants
if __name__=='__main__':
    folder=Path('dict-dev')
    c=Core(21713)
    codes=Codes(c,load_responses(folder),'dev')
    d=take(load('dev'),slice(96,224))
    variants=configurations(codes)
    static_all(c,variants,d,folder,'clean128')
    static_all(c,variants,load('guard_dev'),folder,'guard64',isguard=True)
    static_all(c,variants,d,folder,'alias128',alias=True)
    for alias in (False,True):
        tab=canonical_eval(c,d,alias,True)
        tag='canonical-'+('alias' if alias else 'clean')
        describe(c,{'gender':tab},folder,tag)
        print(tag,summary(tab),flush=True)
