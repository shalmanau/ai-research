"""Offline behavior checks with a local Chromium, independent numerical fixtures."""
from pathlib import Path
import csv
from playwright.sync_api import sync_playwright
base=Path(__file__).resolve().parent
fixtures={float(row['amp']):row for row in csv.DictReader(open(base.parent/'reports/native/reduced/summary.csv')) if row['start']=='3' and row['count']=='4-4'}
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-gpu'])
    page=browser.new_page(viewport={'width':1270,'height':960})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content((base/'clock.html').read_text())
    page.screenshot(path='/tmp/clock-desk.png')
    assert page.locator('#observed').text_content().startswith('9')
    assert page.locator('#computed').text_content().startswith('9')
    out=page.evaluate('payload.runs.map(r=>[r.multiplier,simulate(r.multiplier,Array(8).fill(true))])')
    for amp,row in out:
        for i,v in enumerate(row['radius'][:12]):
            expected=float(fixtures[amp]['norm'+str(i)])
            assert abs(v/expected-1.)<2e-6,(amp,i,v,expected)
    print('validated',len(out)*12,'lengths',flush=True)
    for index,target in [(4,7),(9,9),(17,14)]:
        page.locator('[data-a="'+str(index)+'"]').click()
        assert page.locator('#observed').text_content().startswith(str(target))
    page.locator('[data-a="9"]').click()
    for b in page.locator('input[type=checkbox]').all():b.uncheck()
    assert page.locator('#computed').text_content()=='—'
    page.locator('#restore').click()
    assert page.locator('#computed').text_content().startswith('9')
    for w in [320,375,500,700,780,850,1024,1200]:
        page.set_viewport_size(dict(width=w,height=870))
        page.evaluate('draw()')
        extra=page.evaluate('document.documentElement.scrollWidth-window.innerWidth')
        assert extra==0,(w,extra)
        if w==320:page.screenshot(path='/tmp/clock-phone.png',full_page=True)
    assert not errors,errors
    print('controls, viewports and script execution validated')
    browser.close()
