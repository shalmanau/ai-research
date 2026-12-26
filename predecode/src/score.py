"""Item-wise scoring with SQuAD 1.1 normalized EM and token F1."""
import json,re,collections,unicodedata,string,functools
def norm(s,lang='en'):
    s=s.lower()
    if lang=='en':
        s=''.join(c for c in s if c not in string.punctuation)
        s=re.sub(r'\b(a|an|the)\b',' ',s)
    else:
        s=''.join(c for c in s if c not in string.punctuation and not unicodedata.category(c).startswith('P'))
    return ' '.join(s.split())
def score(p,g,lang='en'):
    a=norm(p,lang);b=norm(g,lang)
    if a==b:return 1.,1.
    x,y=a.split(),b.split()
    if lang in ('zh','th','ja'):x,y=list(a.replace(' ','')),list(b.replace(' ',''))
    common=sum((collections.Counter(x)&collections.Counter(y)).values())
    return 0.,2*common/(len(x)+len(y)) if common else 0.
def golds(pred,answers,lang='en'):
    return [max(x) for x in zip(*(score(pred,y,lang) for y in answers))]
def score_prediction(pred,r,lang='en'):
    return golds(pred,r['answers']['text'],lang)
def lang_of(s):
    if s.startswith('x-'):return s[2:]
    if s=='sber':return 'ru'
    return 'en'
