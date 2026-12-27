"""Small public literature metadata search for proposal-dependent cache state."""
import urllib.request,urllib.parse,json,re,time
from pathlib import Path
terms=[
 '"speculative decoding" "rejected tokens" KV cache numerical',
 '"speculative decoding" "rejected tokens" quantization drift',
 '"rejected" "speculative decoding" "KV cache" correctness',
 '"speculative decoding" "causality" quantization',
 '"speculative" "KV cache" rollback quantization divergence',
 '"batch invariance" "speculative decoding" quantization',
 '"rejected drafts" "KV cache" speculative decoding',
 '"token-wise" quantization "causal leakage" transformer',
 '"dynamic quantization" "prefix consistency"',
 '"prefix consistency" "speculative decoding"',
 '"causal" "MXFP8" speculative attention',
 '"speculative decoding" "numerical" "non-determinism"',
 '"speculative decoding" "rejected" "state" quantized',
 '"speculative decoding" "non-causal" KV',
 '"latent" "rejected tokens" speculative decoding',
]
def search():
 out={}
 for q in terms:
  try:
   url='https://api.openalex.org/works?'+urllib.parse.urlencode(dict(search=q,**{'per-page':12},select='title,doi,publication_year'))
   with urllib.request.urlopen(url,timeout=12) as r:d=json.load(r)
   choices=[dict(title=a.get('title'),doi=a.get('doi'),year=a.get('publication_year')) for a in d['results']]
   out[q]=dict(count=d['meta']['count'],records=choices)
   print(q,len(choices),flush=True)
  except Exception as e: print(q,type(e).__name__,flush=True)
  time.sleep(.5)
 return out
if __name__=='__main__':Path('review_ghost_search.json').write_text(json.dumps(search(),indent=2,ensure_ascii=False)+'\n')
