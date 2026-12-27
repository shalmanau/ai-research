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
        assert page.locator("#rows > details").count() == 50
        page.screenshot(path=str(figures / f"screen-{width}.png"))
        page.locator("#H15 summary.grid").click()
        assert page.locator("#H15 .rankrow b").all_text_contents() == [
            str(i) for i in [1] * 10 + [2, 1, 4, 1, 1, 1, 1, 1, 1, 1]
        ]
        page.locator("#H15 .inside summary").click()
        assert page.locator("#H15 .reason").count() == 20
        check()
        page.select_option("#sort", "bare")
        assert page.locator("#rows > details").evaluate_all("ds=>ds.map(d=>d.id)") == [
            x["id"] for x in b["cards"]
        ]
        page.select_option("#sort", "diff")
        assert page.locator("#rows > details").first.get_attribute("id") == "H11"
        page.fill("#query", "H36")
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
        page.wait_for_selector("#H15 .rankrow")
        page.evaluate(
            "document.querySelectorAll('#rows>details').forEach(e=>e.open=true)"
        )
        page.wait_for_function("document.querySelectorAll('.rankrow').length===100")
        check()
        for row in a["cards"]:
            assert (
                row["hypothesis"]
                in page.locator("#" + row["id"] + " .inside").text_content()
            )
        print(width, "verified 50 cards and 20 ballots offline", flush=True)
        page.close()
    browser.close()
