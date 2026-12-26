"""Offline-only checks for the random-reference stand-alone HTML."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,time,sys,hashlib
file=Path('Jdemo/random.html')
assert file.stat().st_size<5_000_000
with sync_playwright() as s:
 browser=s.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--renderer-process-limit=1'])
 log=[];errs=[];gets=[]
 page=browser.new_page(viewport={'width':1270,'height':1000},locale='ru-RU',offline=True)
 page.on('pageerror',lambda e:errs.append(str(e)))
 page.on('request',lambda e:gets.append((e.url or '')[:60]))
 page.set_content(file.read_text(),wait_until='load',timeout=200000)
 if errs:raise RuntimeError(errs)
 assert page.locator('#results button').count()==3 and page.locator('#language option').count()==20
 for width in (1270,385):
  page.set_viewport_size(dict(width=width,height=1000))
  assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth'),width
  page.screenshot(path=f'data/random_{width}.png',full_page=True)
 for lang,width in [('ru',1270),('ko',385),('ell',1270),('tha',385)]:
  if 'layout' in sys.argv:break
  page.set_viewport_size(dict(width=width,height=1000))
  page.locator('#language').select_option(lang)
  start=time.perf_counter()
  if lang=='ell':page.locator('#run').click()
  else:
   page.locator('#seed').fill('192837465')
   page.locator('#again').click()
  page.wait_for_function('()=>!active',timeout=300000)
  d=page.evaluate('''()=>({trial,lang:byId("language").value,status:byId("status").innerText,
          rows:modes.map(k=>({method:k,hits:answers[k]?.hits,accepted:answers[k]?.accepted,residual:answers[k]?.residual}))})''')
  print(lang,width,'seconds',round(time.perf_counter()-start,1),d,flush=True)
  assert d['status'].startswith('Готово') and d['lang']==lang,d
  if lang!='ell':assert d['trial']==192837465
  if lang in ('ru','ell'):assert d['rows'][0]['hits']==384
  if lang=='ko':assert d['rows'][0]['hits']==380
  if lang=='tha':assert d['rows'][0]['hits']<20
  for i,row in enumerate(d['rows']):
   assert row['residual']<1.e-9
   page.locator('#results button').nth(i).click()
   assert page.locator('#grid [data-hit=true]').count()==row['hits']
   assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth')
   page.locator('#grid .cell').nth(152).click()
   assert page.locator('#channel').input_value()=='153'
   page.locator('#channel').press('Home');page.locator('#channel').press('ArrowRight')
   assert page.locator('#channel').input_value()=='2'
   if i==0:page.screenshot(path=f'data/random_{width}_{lang}.png',full_page=True)
  page.locator('summary').click()
  assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth')
  page.locator('summary').click()
  log.append(d)
 assert not errs,errs
 assert not [u for u in gets if u.startswith('http')],gets
 browser.close()
 if 'layout' not in sys.argv:Path('Jdemo/random_browser.json').write_text(json.dumps(dict(trials=log,sha256=hashlib.sha256(file.read_bytes()).hexdigest()),indent=2,ensure_ascii=False))
