"""Small public model for development, weight revision shared with previous work."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).absolute().parents[1]/'cortex'))
from export import reader
if __name__=='__main__':
    for name in sys.argv[1:]:
        repo,revision,parts=reader.MODELS[name]
        for local in ['config.json','tokenizer.json','model.safetensors']:
            p=reader.fetch(repo+'/resolve/'+revision+'/'+local,repo.split('/')[1]+'/'+local)
            print(p,reader.digest(p),flush=True)
