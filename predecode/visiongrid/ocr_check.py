"""Small independent OCR check for the pilot, no GPU or Qwen weights.
Use an environment with pyyaml, onnxruntime, numpy, pillow, pyarrow and requests.
If disk is tight, --release-download frees only the verified disposable SROIE shard.
"""
import csv,json,sys
from pathlib import Path
sys.argv.append('--smoke')
import visiongrid as v

def main():
    data=v.stream('train',0,64)
    if '--release-download' in sys.argv:
        temp=v.CACHE/'train.parquet'
        assert v.filehash(temp)==v.PARQUET['train'][1]
        temp.unlink()
    if '--local-deps' in sys.argv:
        import os,subprocess
        env={**os.environ,'HOME':str(v.CACHE),'TMPDIR':str(v.CACHE),'PIP_CACHE_DIR':str(v.CACHE/'pip')}
        lib=v.CACHE/'ort'
        if not lib.exists():
            subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-cache-dir',
                      '--no-deps','--quiet','--target',str(lib),'onnxruntime==1.24.4','flatbuffers','coloredlogs','humanfriendly'],
                    env=env,check=True)
        sys.path.insert(0,str(lib))
    v.INFO['deps']={}
    pp=v.PaddleOCR()
    out={}
    for h in (17,None,11,25):
        key='height'+str(h) if h else 'native'
        preds=[]
        for start in range(0,len(data),8):
            group=data[start:start+8]
            preds.extend(pp.predict([v.resize(r.image,h) if h else r.image for r in group]))
        scores=v.np.array([v.score('train_ocr','pp',r,key,0,0,(0,0),p,-1,h or r.image.height)
                         for r,p in zip(data,preds)],dtype=float)
        out[key]=scores
    stats={'n':len(data),'versions':v.INFO['deps'],'source':v.INFO['audit'],
        'accuracy':{k:float(vv.mean()) for k,vv in out.items()},
        'paired_h17_minus_native':v.paired(data,out['height17']-out['native'])}
    with Path('ocr_audit.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=v.LOG[0])
        writer.writeheader()
        writer.writerows(v.LOG)
    Path('ocr_result.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':main()
