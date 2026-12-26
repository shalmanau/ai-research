"""Offline responsive browser verification of live LayerNorm affine updates."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,time,hashlib
file=Path('Jdemo/affine.html')
assert file.stat().st_size<1300000
trials=[]
with sync_playwright() as s:
 browser=s.chromium.launch(executable_path='/usr/bin/chromium',timeout=160000,headless=True,args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--renderer-process-limit=1'])
 for width,height in [(1280,920),(375,820)]:
  context=browser.new_context(viewport=dict(width=width,height=height),offline=True)
  page=context.new_page();errors=[];remote=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.on('request',lambda r:remote.append(r.url) if not r.url.startswith('file:') else None)
  page.set_default_timeout(120000)
  page.set_content(file.read_text(),wait_until='load',timeout=200000)
  if errors:raise RuntimeError(errors)
  assert page.locator('#matrix i').count()==384
  assert 'Поправка вернула' in page.locator('#found').inner_text()
  page.screenshot(path=f'data/affine_home_{width}.png',full_page=True)
  for q,f,mode,t in [(3,'int8',True,'strip'),(6,'fp16',False,'donor'),(0,'int8',False,'donor'),(4,'fp16',True,'strip')]:
   page.select_option('#query',str(q))
   page.locator('#'+f).click()
   page.locator('#known').set_checked(mode)
   page.select_option('#edit',t)
   over=page.evaluate('document.documentElement.scrollWidth-innerWidth')
   assert over<=0,(width,over)
   assert page.locator('#matrix i.active').count()>0
   trials.append(dict(width=width,format=f,known=mode,query=q,target=t,active=page.locator('#matrix i.active').count(),overflow=over))
  assert len(errors)==len(remote)==0,(errors,remote)
  context.close()
 browser.close()
result=dict(sha=hashlib.sha256(file.read_bytes()).hexdigest(),trials=trials)
Path('Jdemo/affine_browser.json').write_text(json.dumps(result,indent=2)+'\n')
print('Checked',len(trials),'offline views',result['sha'])
