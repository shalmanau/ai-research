"""Write explicit SHA256 list for local review. No network, repository or archive changes."""
import hashlib
from pathlib import Path
def run():
 files={Path('corpus/hashes.json')}
 for pat in ('*.py','review_*.cpp','review_rank_*.csv','block_gap.html','block_gap_check.js','*.sha256','*.md','*.json','*.svg','ledger_template.html','ledger_check.js','ledger.html','boost_check.js','boost.html','phase_exp_check.js','phase_exp.html','papers/search.py','papers/lexical_search.py','archive/*.py'):
  files.update(Path('.').glob(pat))
 exclude={'queue_post.py'}
 files={f for f in files if f.name not in exclude and f.is_file()}
 for folder in ('results','zero_search','reserve','online','absent','external','spans','growth','append'):
  for f in Path(folder).rglob('*'):
   if f.suffix not in {'.csv','.json','.npz','.svg'}:continue
   if 'checkpoint' in f.name or '.partial.' in f.name or '.temp.' in f.name:continue
   if folder=='reserve' and f.name.endswith('_queries.npz'):continue
   files.add(f)
 lines=[hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f) for f in sorted(files)]
 Path('PUBLIC.sha256sum').write_text('\n'.join(lines)+'\n')
 # A conservative selection of sources, documentation and aggregated quantities.
 def compact(p):
  if p.suffix=='.npz' or p.name in ('ledger.html','speed_replay.csv','query.csv'):return False
  if p.suffix=='.csv':
   header=set(p.open().readline().strip().split(','))
   if header&{'query','query_row','query_id','query_idx','document_id','label','original_grade','observed_grade'}:return False
  return True
 basic=[p for p in sorted(files) if compact(p)]
 Path('AGGREGATE.sha256sum').write_text('\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f) for f in basic)+'\n')
 print('Aggregate',len(basic),'paths',sum(f.stat().st_size for f in basic),'bytes')
 print('Selected',len(files),'paths',sum(f.stat().st_size for f in files),'bytes')
if __name__=='__main__':run()
