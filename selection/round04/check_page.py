"""Optional UI test. Requires Playwright and local Chromium."""

import shutil
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

base = Path(__file__).resolve().parent
a, b = [
    json.loads((root / "results.json").read_text())
    for root in (base, base / "sensitivity")
]
figures = base / "screens"
figures.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path=shutil.which("chromium"),
        headless=True,
        args=["--disable-dev-shm-usage", "--disable-background-networking"],
    )
    for width in [1280, 390]:
        errors = []
        page = browser.new_page(viewport=dict(width=width, height=960))
        page.set_default_timeout(12000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: errors.append(r.url) if not r.url.startswith("file:") else None,
        )
        page.set_content((base / "index.html").read_text())

        def check():
            assert not errors, errors
            assert page.evaluate("document.documentElement.scrollWidth") <= width

        check()
        assert page.locator("#rows > details").count() == 54
        page.screenshot(path=str(figures / f"screen-{width}.png"))
        page.select_option("#state","run")
        assert page.locator("#rows > details").count()==2
        page.click("#reset")
        page.select_option("#multi","yes")
        assert page.locator("#rows > details").count()==36
        page.select_option("#multi","main")
        for i in range(1,10):
            page.select_option("#group",str(i))
            assert page.locator("#rows > details").count()==6
        page.click("#reset")
        k = a["leaders"][0]
        ar, br = ( {row["id"]: row for row in group["cards"]} for group in [a,b])
        page.locator(f"#{k} summary.grid").click()
        assert page.locator(f"#{k} .rankrow b").all_text_contents() == [
            str(i) for i in ar[k]["ranks"] + br[k]["ranks"]
        ]
        page.locator(f"#{k} .inside summary").click()
        assert page.locator(f"#{k} .reason").count() == ar[k]["top5"] + br[k]["top5"]
        check()
        page.select_option("#sort", "bare")
        assert page.locator("#rows > details").evaluate_all("ds=>ds.map(d=>d.id)") == [
            x["id"] for x in b["cards"]
        ]
        page.select_option("#sort", "diff")
        assert page.locator("#rows > details").first.get_attribute("id") == max(ar, key=lambda x: abs(ar[x]["top5"]-br[x]["top5"]))
        page.fill("#query", "P36")
        assert page.locator("#rows > details").count() == 1
        page.click("#reset")
        page.select_option("#sort", "id")
        for idx, r in enumerate(a["judges"] + b["judges"]):
            page.select_option("#who", str(idx))
            assert r["risk"] in page.locator("#ballot").text_content()
            assert r["rule"] in page.locator("#ballot").text_content()
            assert all(
                reason in page.locator("#ballot").text_content()
                for reason in r["reasons"].values()
            )
            check()
        page.click("#ballot a")
        page.wait_for_selector("#" + b["judges"][-1]["order"][0] + " .rankrow")
        page.evaluate(
            "document.querySelectorAll('#rows>details').forEach(e=>e.open=true)"
        )
        page.wait_for_function("document.querySelectorAll('.rankrow').length===108")
        check()
        refs=json.loads((base / "sources.json").read_text())
        for row in a["cards"]:
            card = page.locator("#" + row["id"] + " .inside")
            assert card.locator("a").first.get_attribute("href") == refs[row["id"]]["url"]
            assert refs[row["id"]]["delta"] in card.text_content()
            assert (
                row["hypothesis"]
                in page.locator("#" + row["id"] + " .inside").text_content()
            )
        print(width, "verified 54 cards and 20 ballots offline", flush=True)
        page.close()
    browser.close()
