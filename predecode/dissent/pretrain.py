from fetch import read,tasks
import time,sys
tasks['intents']=('mteb/amazon_massive_intent/resolve/940fd47a81eaa7f2cc7b129674d945d618ac38c2/{s}/{l}.json.gz',[])
ls=['en']+'de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
for l in ls:
 d=read('massive',l,'train')
 if l=='en':v=d
 print(l,len(d),len(set(z['label'] for z in d)),sum((x['id'],x['label'])!=(y['id'],y['label']) for x,y in zip(d,v)),flush=True)
d=read('intents','en','train')
print('intent',len(d),len(set(z['label'] for z in d)),sum((x['id'],x['text'])!=(y['id'],y['text']) for x,y in zip(d,v)),flush=True)
