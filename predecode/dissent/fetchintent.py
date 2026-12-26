from fetch import read,tasks
import time,sys
tasks['intents']=('mteb/amazon_massive_intent/resolve/940fd47a81eaa7f2cc7b129674d945d618ac38c2/{s}/{l}.json.gz',[])
for l in ['en']+'de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split():
 d=read('intents',l,'test'); v=read('massive',l,'test')
 print(l,len(d),len(set(z['label'] for z in d)),sum((x['id'],x['text'])!=(y['id'],y['text']) for x,y in zip(d,v)),flush=True)
 time.sleep(.5)
