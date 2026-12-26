"""Independent comparison of 000, 111 and teacher with the fixed AA and AQ measurements.
Read-only. Pass a directory containing pg.npz and pg.json for long input comparison.
"""
from pathlib import Path
import numpy as np
import sys,json
from summarize_aq_paths import load,HERE

def check(tag,src):
    pos,stats=load(tag)
    if tag=='validation':
        meta=json.loads((src/'manifest.json').read_text())
        assert meta['fields']==['agree','accuracy','nll','kl']
        with np.load(HERE/'aq-validation-paths.npz') as f:assert meta['input'][tag]['ids_sha']==f['token_sha'].item()
        with np.load(src/'validation.npz') as f:
            raw=np.stack([f[k] for k in ('8_native','8_hstart','10_native')])
        offset=0
    else:
        meta=json.loads((src/'pg.json').read_text())
        with np.load(HERE/'aq-pg-paths.npz') as f:assert meta['digest']==f['token_sha'].item()
        with np.load(src/'pg.npz') as f:
            order=list(f['keys']);raw=f['stats'][[order.index(k) for k in ('raw-8','lead-8','raw-10')]]
        offset=4
    for i,label in enumerate(['000','111','teacher']):
        ref=raw[i,np.arange(len(pos))[:,None],pos-offset,:].astype('d')
        pred=stats[:,[0,7,8][i],:,:][...,[2,3,1,0]]
        assert ref.shape==pred.shape
        loss_err=np.abs(ref[:,:,2:]-pred[:,:,2:])
        cls_err=(ref[:,:,:2]!=pred[:,:,:2])
        print(tag,label,'N',len(pos)*pos.shape[1],'max NLL and KL error',loss_err.max((0,1)),
                'mean',loss_err.mean((0,1)), 'mismatched top1 agreement/accuracy',cls_err.sum((0,1)))
        assert np.isfinite(loss_err).all() and loss_err.mean()<.005
if __name__=='__main__':
    check('validation',HERE.parent/'data/hstart')
    if len(sys.argv)>1:check('pg',Path(sys.argv[1]))
