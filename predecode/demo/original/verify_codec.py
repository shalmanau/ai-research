"""Compare independent tokenizer on original, multilingual and punctuation-heavy inputs."""
import random,json,sys
from pathlib import Path
from tokenizers import Tokenizer
from subprocess import run
C=Path(__file__).resolve().parent
LEX=Path('cache/native/LoopLM-Llama3Arch-2x10-Muon/tokenizer.json').resolve()
def inputs():
    yield from ["Однажды на прогулке...","The capital of France is","Привет,  WORLD. 'T 'RE café",
                "def f(x):\n\treturn len(x)\n", "中國の月に ٣١ Ⅷ", '🎄♬Ωx\u200b\u2007', "It’s 901428748 ¡Hola!",
                "<|begin_of_text|>Good<|end_of_text|>", "7"+" "*17+"=> \n\n   a\n", "aß—E 1.28e-09"]
    rng=random.Random(434872)
    words=['Москва','полосатый','interesting','Europe','as soon as','…','\\sqrt','。','?!','≠','12.0',
           'x_t+1','and',' or','I','39','ж',"'ve","'S",'«', '?','\n','\r\n','\t','\u00a0','👍','  ','     ',
           'ñ','más','ő','ı','ß','あ','ک','أطلس','βδ','北京','ССТ','небо','Earth','9','–','{x}','input',' mySpace']
    for i in range(1500):yield ''.join(rng.choices(words,k=rng.randint(1,20)))
    for i in range(1000):yield ''.join(rng.choices('yestheAND230/;()!!.abc-dКРУмолоткофлюпросттёж',k=rng.randint(1,100)))
def main():
    source=(C/'codec.js').read_text()+"""
const fs=require('node:fs');let codec=new Words(JSON.parse(fs.readFileSync(process.argv[1])));
const queries=JSON.parse(fs.readFileSync(0,'utf-8'));
process.stdout.write(JSON.stringify(queries.map(x=>{const ids=codec.encode(x);return [ids,codec.decode(ids)];})));
"""
    t=Tokenizer.from_file(str(LEX));test=list(inputs())
    y=run(['node','-e',source,str(LEX)],capture_output=True,check=True,input=json.dumps(test).encode())
    data=json.loads(y.stdout);assert len(data)==len(test)
    errs=[]
    for s,(q,u) in zip(test,data):
        r=t.encode(s,add_special_tokens=False).ids
        if q!=r or u!=s:errs.append([s,q,r,u])
    for a in errs[:6]:print(a[:1],a[1][:20],a[2][:20])
    print('tokenizer comparisons',len(test),'errors',len(errs))
    assert not errs
if __name__=='__main__':main()
