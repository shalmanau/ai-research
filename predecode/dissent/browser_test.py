from pathlib import Path
from playwright.sync_api import sync_playwright
import json
with sync_playwright() as s:
 browser=s.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--renderer-process-limit=1'])
 log=[];errs=[]
 page=browser.new_page(viewport={'width':1270,'height':1000},locale='ru-RU',offline=True)
 page.on('pageerror',lambda e:errs.append(str(e)))
 page.set_content(Path('demo/commands.html').read_text(),wait_until='load')
 page.wait_for_selector('#results .rline')
 page.screenshot(path='data/demo_wide.png',full_page=True)
 print('init',page.locator('#winner').text_content())
 print('methods',page.evaluate('()=>RUS.length'))
 assert page.evaluate('()=>RUS.length')==78
 for w in [1270,385]:
  page.set_viewport_size({'width':w,'height':920})
  for lang in ('de','nl','ar','ru'):
   page.locator('#languages [data-v='+lang+']').click()
   assert page.locator('#command').get_attribute('lang')==lang
   for mode in ('massive','intents'):
    page.locator('#tasks [data-v='+mode+']').click()
    for j in range(4):
     page.locator('#examples button').nth(j).click()
     score=page.locator('#code').inner_text(); assert score
     assert page.locator('#results .rline').count()==3
     log.append((w,lang,mode,j,score))
    assert page.locator('#sample .profile i').count()==24
    assert page.locator('#bars .brow').count()==page.evaluate("()=>NEURAL[state.languages]?(NEURAL[state.languages][state.tasks].head_assign!==undefined?7:5):3")
    page.locator('#next').click()
    assert page.locator('#outcome').is_hidden()
    page.locator('#reveal').click()
    assert page.locator('#outcome').is_visible()
    assert page.locator('#textX').text_content()
    assert page.locator('#trueExample').text_content()
    if w<500:
     page.screenshot(path='data/demo_'+lang+'.png',full_page=True)
     assert page.evaluate('()=>document.documentElement.scrollWidth<=innerWidth'),lang
    page.locator('#previous').click()
    if lang in ('ru','ar'):
     page.locator('#methods [data-v=propagate]').click()
     assert page.locator('#results .rline').count()==3
     page.locator('#methods [data-v=consensus]').click()
    page.locator('#clear').click()
    assert page.locator('#results .rline').count()==0
    page.locator('#command').fill('12345 💡 ??? <script>alert(1)</script>')
    assert page.locator('script').count()==1
 page.locator('summary').click()
 assert 'Правильные' in page.locator('.intro').inner_text()
 assert not errs,errs
 browser.close()
 Path('demo/browser_check.json').write_text(json.dumps(log,indent=2,ensure_ascii=False))
 print('ok',len(log))
