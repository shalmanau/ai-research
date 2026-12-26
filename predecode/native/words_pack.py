"""BJ. Check the full design before revealing any scores. One context, one pass for all readouts."""
from pathlib import Path
from jobs import make
import sys,json
def pack(name):
    config=json.loads(Path('reports/native/wordpath/fixed.json').read_text())
    body=f'plan={config!r}\n'+"""
import wordstress as w,wordvariants,prove_words
t.set_num_threads(1)
prove_words.test()
if os.getenv('CHECK_ASSEMBLY'):
    print('assembly passed')
else:
    getfiles('llama')
    tok=w.Tokenizer.from_file(str(w.get('llama','tokenizer.json')))
    assert wordvariants.contract(tok)==plan
    tasks([lambda d:w.job(OUT,['lambada','lambval','books'],d,plan),
           lambda d:w.job(OUT,['lambtest','identical'],d,plan)])
"""
    make(name,body,'external wordsources longtexts wordvariants wordchoice wordpath wordrun wordstress prove_words')
if __name__=='__main__':pack(sys.argv[1])
