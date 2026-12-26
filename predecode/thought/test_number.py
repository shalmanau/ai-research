"""Frozen parser adversarial cases and billing checks. No model weights required."""
from pathlib import Path
import sys
from thought.questions import QCodec,Tokenizer

def test(path):
    t=QCodec(Tokenizer.from_file(str(path)))
    assert [len(t.suffix),len(t.neutral),len(t.challenge)]==[7,21,24]
    positive={'1\n}':'1',' -523.6 }':'-523.6','1,202,882}':'1202882',
              '2}\nThus': '2','12} 12':'12','0}':'0','+0.14}':'+0.14','1,200.20}':'1200.20'}
    negative=['1','3.5.0}','1,20}','2/3}',r'2\frac{1}{3}}','23 dollars}','23$}','answer 10}','1,}','NaN}','}{','3e2}','−23}']
    for x,label in list(positive.items())+[(x,'') for x in negative]:
        ids=t.encode(x)
        assert t.number(ids)==(label,len(ids),int(bool(label))),x
    print('strict numbers',len(positive),'valid',len(negative),'rejected, all tokens charged')
if __name__=='__main__':test(Path(sys.argv[1])/'tokenizer.json')
