"""Offline-only checks of the standalone channel demo with Chromium."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,sys,time
with sync_playwright() as s:
 browser=s.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--renderer-process-limit=1'])
 log=[];errs=[];gets=[]
 page=browser.new_page(viewport={'width':1270,'height':1000},locale='ru-RU',offline=True)
 page.on('pageerror',lambda e:errs.append(str(e)))
 page.on('request',lambda e:gets.append((e.url or '')[:60]))
 # This workspace blocks file:// navigation. Feed the exact HTML to
 # a blank offline document, with no network origin or file permissions.
 page.set_content(Path('Jdemo/channels.html').read_text(),wait_until='load',timeout=200000)
 page.wait_for_selector('#answers .response')
 assert page.locator('#metrics tr').count()==10
 for size in (1270,385):
  page.set_viewport_size(dict(width=size,height=940));page.screenshot(path=f'data/ch{size}.png',full_page=True)
  for lang in ('ko','ru'):
   page.locator('#lang').select_option(lang)
   for c in ('strict','small','noise','full'):
    page.locator('#cond').select_option(c)
    for m in ('mid','raw','coarse','fine'):
     page.locator('#choice').select_option(m)
     assert page.locator('#metrics [data-match=true]').count()==1
     assert page.locator('#answers .response').count()==4
     assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth'),size
    page.locator('#next').click();page.locator('#back').click()
    assert page.locator('#ordinal').inner_text()=='1 из 12'
 if 'layout' not in sys.argv:
  for lang,choice,rpt,width in [('ru','fine',False,1270),('ru','raw',True,385),('ko','fine',False,385)]:
   page.set_viewport_size(dict(width=width,height=1000))
   page.locator('#lang').select_option(lang);page.locator('#choice').select_option(choice)
   start=time.perf_counter();page.locator('#'+('repeat' if rpt else 'run')).click()
   page.wait_for_function('()=>!active',timeout=200000)
   d=page.evaluate('()=>({n:Number(el("recovered").innerText),seed,progress:el("progress").innerText,status:el("status").innerText,gold:equal(answers.original,gold),agreement:equal(answers.original,answers.restored),broken:equal(answers.original,answers.broken),reference:equal(answers.original,bytes(local().orig))})')
   print('elapsed',time.perf_counter()-start,lang,choice,d,flush=True)
   assert 'готово' in d['progress'] and d['reference']>=5946
   if rpt:assert d['seed']==log[-1]['seed'] and d['broken']==log[-1]['broken']
   if choice=='fine':assert d['n']==384 and d['agreement']==5948
   log.append(dict(language=lang,method=choice,**d))
   page.screenshot(path=f'data/ch_{lang}_{choice}.png',full_page=True)
   assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth')
  for j,mode in enumerate(('second','exchange','recover')):
   page.set_viewport_size(dict(width=1270 if j!=1 else 385,height=1140))
   page.locator('#lang').select_option('ru')
   page.locator('#'+mode).click()
   page.wait_for_function('()=>!active',timeout=200000)
   d=page.evaluate('()=>({n:Number(el("recovered").innerText),seed,progress:el("progress").innerText,status:el("status").innerText,gold:equal(answers.original,gold),agreement:equal(answers.original,answers.restored),broken:equal(answers.original,answers.broken),reference:equal(answers.original,bytes(local().orig)),drift:el("drift").innerText,steps:steps.map(s=>el(s).querySelector("strong").innerText)})')
   print('probe',mode,d,flush=True)
   assert d['reference']==5948 and 'готово' in d['progress']
   assert all(v.endswith('/384') for v in d['steps'][:j+1])
   if j:assert d['seed']==log[-1]['seed'] and d['broken']==log[-1]['broken'] and d['drift']
   if mode!='exchange':assert d['n']==384 and d['agreement']==5948
   else:assert d['n']<=48 and d['agreement']<3000
   assert page.locator('#metrics [data-match=true]').count()==1
   assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth')
   log.append(dict(language='ru',method=mode,**d))
   page.screenshot(path=f'data/ch_ru_{mode}.png',full_page=True)
 assert not errs,errs
 assert all(url.startswith(('file:','blob:','data:')) for url in gets),gets
 browser.close()
 if log:Path('Jdemo/browser_check.json').write_text(json.dumps(log,indent=2,ensure_ascii=False))
 print('ok',len(log),len(gets),flush=True)
