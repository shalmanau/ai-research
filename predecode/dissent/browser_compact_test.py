"""Offline-only checks for the final-branch experiment."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,time,sys,hashlib
file=Path('Jdemo/compact.html')
assert file.stat().st_size<12_000_000
with sync_playwright() as s:
 browser=s.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--renderer-process-limit=1'])
 log=[];errs=[];gets=[]
 page=browser.new_page(viewport={'width':1270,'height':1000},locale='ru-RU',offline=True)
 page.on('pageerror',lambda e:errs.append(str(e)))
 page.on('request',lambda e:gets.append((e.url or '')[:60]))
 page.set_content(file.read_text(),wait_until='load',timeout=200000)
 if errs:raise RuntimeError(errs)
 assert page.locator('#presets button').count()==6 and page.locator('#which option').count()==8
 for width in (1270,385):
  page.set_viewport_size(dict(width=width,height=1000))
  assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth'),width
  page.screenshot(path=f'data/compact_home_{width}.png',full_page=True)
 for j,(m,lang,width) in enumerate([('project','en',1270),('teacher','ko',385),('skip','en',1270),('full','ko',385),('plane100','en',1270),('orth0','ko',385)]):
  page.set_viewport_size(dict(width=width,height=1000))
  page.locator('#lang').select_option(lang)
  page.locator('#which').select_option(str(j))
  if j==0:page.locator('#run').click()
  else:page.locator('#choose-'+m).click()
  page.wait_for_function('()=>!active',timeout=120000)
  d=page.evaluate('''()=>({mode,seed:lastSeed,hits:result.hits,accepted:result.accepted,residual:result.residual,answers:showQuery()})''')
  print(lang,width,m,d,flush=True)
  assert d['mode']==m and d['seed']==192837465 and d['residual']<1.e-9
  if m in ['project','full','orth0']:assert d['hits']==384 and d['answers']['selected']==d['answers']['restored']
  assert page.locator('#grid [data-found=true]').count()==d['hits']
  assert page.locator('#seed').evaluate('(el)=>el.clientWidth>=135')
  assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth')
  page.screenshot(path=f'data/compact_{m}.png',full_page=True)
  log.append(d)
 page.locator('#again').click()
 page.wait_for_function('()=>!active',timeout=120000)
 assert page.evaluate('()=>lastSeed!==192837465 && result.hits===384')
 page.locator('#seed').fill('0');page.locator('#run').click()
 assert 'Введите целый' in page.locator('#status').text_content()
 page.locator('summary').click()
 assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth')
 assert not errs,errs
 assert not [u for u in gets if u.startswith('http')],gets
 browser.close()
 Path('Jdemo/compact_browser.json').write_text(json.dumps(dict(trials=log,sha256=hashlib.sha256(file.read_bytes()).hexdigest()),indent=2,ensure_ascii=False))
