"""Audit preserved planes and frozen branch swaps. No model or corpus download."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent/'results'
DIR=ROOT/'channel_lineage'
def read(name):return list(csv.DictReader((ROOT/('channel_lineage_'+name+'.csv')).open()))
def mass(x,y):return np.square(x.T@y).sum()*.5
def check(a,b):assert np.isclose(float(a),float(b),rtol=1.e-9,atol=1.e-11),(a,b)
def run():
 meta=json.loads((DIR/'inputs.json').read_text())
 tags=list(meta)
 multi=[k for k in ['e5m','base','para'] if k in tags]
 assert 'e5m' in tags
 ref={};seen=set()
 for k,rec in meta.items():
  with np.load(DIR/(k+'.npz')) as e:ref[k]=dict(e)
  assert len(set(ref[k]['idx']))==1536 and len(ref[k]['length'])==1536
  assert rec['branch_error']<5.e-5 and rec['tokens']==sum(ref[k]['length'])
  assert len(rec['checkpoint'][1])==40 and len(rec['checkpoint'][2])==64
  assert rec['checkpoint'][2] not in seen
  seen.add(rec['checkpoint'][2])
  assert all(np.allclose(a.T@a,np.eye(2),atol=1.e-9) for key,a in ref[k].items() if key.startswith(('A_','U_')))
 assert meta['e5m']['mean_error']<5.e-5
 for group in (multi,[k for k in tags if k not in multi]):
  if not group:continue
  first=group[0]
  for k in group:
   assert np.array_equal(ref[k]['idx'],ref[first]['idx']) and np.array_equal(ref[k]['length'],ref[first]['length'])
   assert meta[k]['tokenizer']==meta[first]['tokenizer']
 assert len({q['corpus'] for q in meta.values()})==1
 assert all(np.array_equal(np.sort(ref[k]['idx']),np.sort(ref['e5m']['idx'])) for k in tags)
 rows=read('native');links=read('cross');edits=read('swaps')
 assert len(rows)==len(tags)*6 and len(links)==len(tags)**2*2 and len(edits)==len(multi)*(2+3*(len(multi)-1))*2
 assert len({(r['model'],r['readout'],r['method']) for r in rows})==len(rows)
 assert len({(r['backbone'],r['donor'],r['readout']) for r in links})==len(links)
 assert len({(r['backbone'],r['donor'],r['readout'],r['mode']) for r in edits})==len(edits)
 for q in rows:
  p=ref[q['model']]
  check(q['mass'],mass(p['A_'+q['readout']],p['U_'+q['method']]))
  assert float(q['s1'])<=float(q['s2'])<=float(q['s3'])
  assert float(q['e1'])<=float(q['e2'])<=float(q['e3'])<=float(q['e4'])
  check(q['ratio34'],float(q['e4'])/float(q['e3']))
  if q['method']=='odd':print(q['model'],q['readout'],'plane',round(float(q['mass']),6),'spectral ratio',round(float(q['ratio34']),4))
 for q in links:
  p=ref[q['backbone']];other=ref[q['donor']];key='A_'+q['readout']
  check(q['measured'],mass(p[key],other[key]))
  check(q['static'],mass(p[key],other['U_odd']))
 for q in edits:
  if q['mode']=='off':
   check(q['suppression_e5'],1.)
   check(q['suppression_native'],1.)
  if q['backbone']==q['donor']:
   check(q['native_overlap'],1.);check(q['output_cos'],1.)
   rec=next(r for r in rows if r['model']==q['backbone'] and r['method']=='odd' and r['readout']==q['readout'])
   check(q['suppression_native'],rec['suppression'])
   check(q['donor_static'],rec['mass'])
   if q['backbone']=='e5m':
    check(q['variance_ratio2'],1.);check(q['variance_ratio3'],1.)
  if q['backbone']=='e5m':
   check(q['native_overlap'],q['e5_overlap'])
   check(q['suppression_native'],q['suppression_e5'])
 print('Checked',len(rows),'native variants',len(links),'plane pairs',len(edits),'interventions with readouts',tags)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
