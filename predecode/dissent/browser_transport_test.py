"""Offline-only Chromium checks for the quantization demonstration."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,time,sys,hashlib
file=Path('Jdemo/transport.html')
assert file.stat().st_size<5_000_000
with sync_playwright() as s:
 browser=s.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--renderer-process-limit=1'])
 log=[];errs=[];gets=[]
 page=browser.new_page(viewport={'width':1270,'height':1000},locale='ru-RU',offline=True)
 page.on('pageerror',lambda e:errs.append(str(e)))
 page.on('request',lambda e:gets.append((e.url or '')[:60]))
 # The local Chromium blocks file:// navigation. Feed the exact HTML to
 # a blank offline document, with no network origin or file permissions.
 page.set_content(file.read_text(),wait_until='load',timeout=200000)
 if errs:raise RuntimeError(errs)
 assert page.locator('#live tr').count()==6
 assert page.locator('#pool tr').count()==19
 for width in (1270,385):
  page.set_viewport_size(dict(width=width,height=1000))
  assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth'),width
  page.screenshot(path=f'data/transport_{width}.png',full_page=True)
 for trial in ([0] if 'once' in sys.argv else [0,1]):
  if 'layout' in sys.argv:break
  width=1270 if trial==0 else 385
  page.set_viewport_size(dict(width=width,height=1000))
  start=time.perf_counter()
  if trial==0:
   page.locator('#seed').fill('192837465')
   page.locator('#repeat').click()
  else:page.locator('#run').click()
  page.wait_for_function('()=>!active',timeout=300000)
  d=page.evaluate('''()=>({seed:trialNumber,status:byId("status").innerText,
          original,broken:countEqual(broken,original),rows:trials.map(k=>({method:k,hits:results[k]?.hits,same:results[k]?.same,
          accepted:results[k]?.accepted,bytes:results[k]?.bytes,residual:results[k]?.residual,error:results[k]?.relative,cos:results[k]?.cos}))})''')
  print('seconds',round(time.perf_counter()-start,1),d,flush=True)
  assert d['status'].startswith('Готово'),d
  if trial==0:assert d['seed']==192837465
  actual=json.loads(Path('data/transport.json').read_text())['audit']['reference']
  assert d['original']==actual
  if trial:assert d['seed']!=log[-1]['seed']
  for row in d['rows']:
   assert row['residual']<1.e-8 and row['bytes']>0
   if row['method'] in ('f32','receiver','chol16','chol_mu8'):assert row['hits']==384 and row['same']==24 and row['accepted']
   else:assert row['hits']<30 and row['same']<12 and not row['accepted']
  assert all(d['rows'][1][k]==d['rows'][2][k] for k in ['bytes','error','cos'])
  for i,row in enumerate(d['rows']):
   page.locator('#live button').nth(i).click()
   assert page.locator('#view').input_value()==row['method']
   assert page.locator('#grid [data-hit=true]').count()==row['hits']
   assert page.locator('#feature tbody tr').count()==4
   assert page.locator('#samples tbody tr').count()==4
   assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth'),width
  page.locator('#view').select_option('f16')
  page.locator('#next').click();page.locator('#prev').click()
  assert page.locator('#example').inner_text()=='1 из 12'
  page.locator('#channel').press('Home');page.locator('#channel').press('ArrowRight')
  assert page.locator('#channel').input_value()=='2'
  page.locator('#grid .cell').nth(152).click()
  assert page.locator('#channel').input_value()=='153'
  for mode in ('f16','receiver','chol_mu8'):
   page.locator('#view').select_option(mode)
   page.screenshot(path=f'data/transport_{width}_{mode}.png',full_page=True)
  page.locator('summary').first.click()
  assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth'),width
  page.locator('summary').first.click()
  log.append(d)
 worker=page.evaluate("()=>runtime")
 assert worker.startswith("blob:null/")
 outside=[url for url in gets if url!=worker]
 assert not errs and not outside,(errs,outside)
 browser.close()
 if log:
  out=dict(size=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),outside_requests=outside,local_worker_loads=len(gets),page_errors=errs,tests=log)
  Path('Jdemo/transport_browser.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print('Offline browser checks passed',flush=True)
