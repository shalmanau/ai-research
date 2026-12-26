"""Embed the fixed training-only vocabulary, not a local corpus, in the standalone script."""
from pathlib import Path
import zlib,base64,hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cortex.pack import package
if __name__=='__main__':
    b=Path('budget/stories4096.json').read_bytes()
    text=base64.b64encode(zlib.compress(b,9)).decode()
    files=['budget/'+p+'.py' for p in ['corpora','network','train','eval_depth','driver']]+['native/source.py']
    package(files,f"""sys.path[:0]=[str(TEMP/'budget'),str(TEMP/'native')]
import hashlib,base64,zlib
from driver import run
lex=TEMP/'stories4096.json'
b=zlib.decompress(base64.b64decode({text!r}))
assert hashlib.sha256(b).hexdigest()=={hashlib.sha256(b).hexdigest()!r}
lex.write_bytes(b)
run(OUT,lex)
""",'runs/'+sys.argv[1]+'.py')
