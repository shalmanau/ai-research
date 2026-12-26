"""Small pinned dependency for an isolated, reproducible lexical baseline."""
from pathlib import Path
import requests,hashlib
name='snowballstemmer-3.0.1-py3-none-any.whl'
digest='6cd7b3897da8d6c9ffb968a6781fa6532dce9c3618a4b127d920dab764a19064'
dest=Path('.deps')/name
if __name__=='__main__':
 dest.parent.mkdir(exist_ok=True)
 if not dest.exists():
  meta=requests.get('https://pypi.org/pypi/snowballstemmer/3.0.1/json',timeout=30)
  meta.raise_for_status()
  url=next(i['url'] for i in meta.json()['urls'] if i['filename']==name)
  assert url.startswith('https://files.pythonhosted.org/packages/')
  r=requests.get(url,timeout=30);r.raise_for_status()
  assert hashlib.sha256(r.content).hexdigest()==digest
  dest.write_bytes(r.content)
 assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
 print(dest,'verified')
