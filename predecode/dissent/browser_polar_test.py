"""One-packet polarity solver and global sign ambiguity, desktop and mobile."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,time,hashlib
file=Path('Jdemo/polarity.html')
assert file.stat().st_size<1_000_000
with sync_playwright() as s:
 browser=s.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--renderer-process-limit=1'])
 log=[];errs=[];gets=[]
 page=browser.new_page(viewport={'width':1270,'height':1000},locale='ru-RU',offline=True)
 page.on('pageerror',lambda e:errs.append(str(e)))
 page.on('request',lambda e:gets.append((e.url or '')[:60]))
 page.set_content(file.read_text(),wait_until='load',timeout=200000)
 if errs:raise RuntimeError(errs)
 for lang,width in [('ell',1270),('ru',385),('ko',1270),('tha',385)]:
  page.set_viewport_size(dict(width=width,height=1000))
  assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth'),width
  page.locator('#lang').select_option(lang)
  page.locator('#run').click()
  page.wait_for_function('()=>!working',timeout=120000)
  d=page.evaluate('''()=>({seed,lang:byId("lang").value,residual:answer.residual,l1:compareSigns(answer.l1,truth),first:compareSigns(answer.first,truth)})''')
  print(lang,width,d,flush=True)
  assert d['lang']==lang and d['seed']==192837465 and d['residual']<1.e-9
  if lang!='tha':assert d['l1']==384
  if lang=='ell':assert d['first']==254
  for m in ['first','l1']:
   page.locator('#'+m).click()
   original=page.locator('#grid [data-found=true]').count()
   assert max(original,384-original)==d[m]
   page.locator('#flip').click()
   assert page.locator('#bytes').text_content()=='0 байт'
   assert page.locator('#grid [data-found=true]').count()==384-original
   page.locator('#anchor').check()
   corrected=page.locator('#grid [data-found=true]').count()
   page.locator('#flip').click()
   assert page.locator('#grid [data-found=true]').count()==corrected
   if m=='l1' and lang!='tha':assert corrected==384
   if m=='l1':page.screenshot(path=f'data/polar_{lang}.png',full_page=True)
   page.locator('#anchor').uncheck()
  assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth')
  log.append(d)
 page.locator('#fresh').click();page.wait_for_function('()=>!working',timeout=120000)
 assert page.evaluate('()=>seed!==192837465 && answer!=null')
 page.locator('#seed').fill('0');page.locator('#run').click()
 assert 'Введите целый' in page.locator('#status').text_content()
 page.locator('summary').click()
 assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth')
 assert not errs,errs
 assert not [u for u in gets if u.startswith('http')],gets
 browser.close()
 Path('Jdemo/polar_browser.json').write_text(json.dumps(dict(trials=log,sha256=hashlib.sha256(file.read_bytes()).hexdigest()),indent=2,ensure_ascii=False))
