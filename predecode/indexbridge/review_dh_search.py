"""Public bibliographic metadata search for the DH review. No raw paper text saved."""
import urllib.request,urllib.parse,json,re,time
from pathlib import Path
terms=[
 '"speculative decoding" "proposal-dependent"',
 '"speculative sampling" "proposal-dependent" verification',
 '"speculative decoding" "context-dependent" target distribution',
 '"speculative decoding" "draft-dependent" target',
 '"speculative decoding" "target depends" draft',
 '"speculative decoding" "conditional target distribution" coupling',
 '"speculative decoding" approximate "target model" "total variation"',
 '"speculative decoding" "inexact" verifier total variation',
 '"speculative decoding" "lossless" "floating-point" distribution',
 '"speculative decoding" quantization "distribution shift" verifier',
 '"speculative decoding" acceptance probabilistic "numerical errors"',
 '"speculative decoding" "perturbation" target distributions',
 '"speculative decoding" "Lipschitz" acceptance probabilities',
 '"speculative decoding" "stability" target distributions verification kernels',
 '"speculative decoding" "imperfect" target model verification',
 '"speculative sampling" "maximal coupling" robustness mismatch',
 '"speculative decoding" "lossy" "total variation" optimal transport',
 '"speculative decoding" "mismatched" target distribution conditional',
 '"speculative decoding" "distribution mismatch" theoretical guarantees',
 '"maximal coupling" "Lipschitz" coupling kernels',
 '"maximal coupling" "sensitivity" discrete couplings',
 '"maximal coupling" "continuity" finite probability measures',
 '"optimal couplings" "Lipschitz stability" total variation',
 '"rejection sampling" "proposal-dependent" acceptance bias',
 '"multiple-try Metropolis" "candidate-dependent" target probabilities',
 '"inexact" "Metropolis-Hastings" noisy accept kernel perturbation total variation',
 '"robust" "maximal coupling" uncertain distribution total variation',
 '"speculative decoding" "adaptive verification" exact sampling',
 '"speculative decoding" "output distribution" verifier target draft choices',
 '"speculative decoding" "candidate-dependent" acceptance distribution',
]
def search():
 seen={};counts=[]
 for j,q in enumerate(terms):
  try:
   url='https://api.openalex.org/works?'+urllib.parse.urlencode(dict(search=q,**{'per-page':40},select='title,doi,publication_year'))
   with urllib.request.urlopen(url,timeout=18) as r:d=json.load(r)
   n=d['meta']['count'];counts.append(n)
   for a in d['results']:
    title=a.get('title') or ''
    if not re.search('specul|coupl|transport|metropolis|rejection|verifi|mismatch|correct|lossless|stabil|approxima|faith|preserving|history|non.?causal|determin|equivalen',title,re.I):continue
    key=(a.get('doi') or title).casefold()
    if key not in seen:seen[key]=[a.get('doi'),title,a.get('publication_year'),[]]
    if j not in seen[key][-1]:seen[key][-1].append(j)
   print(j,n,len(seen),flush=True)
  except Exception as e: print(j,type(e).__name__,flush=True);counts.append(None)
  time.sleep(.45)
 return dict(queries=terms,counts=counts,works=list(seen.values()))
if __name__=='__main__':Path('dh_search.tmp').write_text(json.dumps(search(),ensure_ascii=False)+'\n')
