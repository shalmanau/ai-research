"""Qwen3 0.6B shares the exact Qwen3-8B tokenizer (both HF repos checked)."""
from thought.assets import receive
from guard.data import CACHE
import os,json,hashlib
SMALL='Qwen/Qwen3-0.6B'
REV='c1899de289a04d12100db370d81485cdf75e47ca'
BIG='Qwen/Qwen3-8B'
BIG_REV='b968826d9c46dd6066d109eabc6255188de91218'
TOK='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
WEIGHTS='f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
def fetch():
    root=CACHE/'q3-small'
    prefix='https://huggingface.co/'+SMALL+'/resolve/'+REV+'/'
    for file,h in [('config.json',None),('tokenizer.json',TOK),('model.safetensors',WEIGHTS)]:
        receive(prefix+file,root/file,h)
    receive('https://huggingface.co/'+BIG+'/resolve/'+BIG_REV+'/tokenizer.json',root/'q3-target-tokenizer.json',TOK)
    return root
if __name__=='__main__':print(fetch())
