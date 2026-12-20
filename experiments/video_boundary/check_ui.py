"""Optional offline Chromium test."""

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).parent.resolve()
d = json.loads((root / "audit.json").read_text())
with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROME_PATH"), args=["--disable-gpu"]
    )
    for w in (360, 1280):
        page = browser.new_page(viewport={"width": w, "height": 900})
        faults = []
        page.on("pageerror", lambda e: faults.append(str(e)))
        page.goto((root / "index.html").as_uri())
        for case, r in d.items():
            ep = int(case == "last_file")
            for decoder in ("pyav", "torchcodec"):
                for rule in (0, 1, 2):
                    got = page.evaluate(
                        """([s,b,r])=>{for(const [id,v] of [['scenario',s],['reader',b],['rule',r]]){const el=document.getElementById(id);el.value=v;el.onchange()}
      return Array.from(document.querySelectorAll('button'),x=>{x.click();return [document.getElementById('photo').textContent,document.documentElement.scrollWidth<=innerWidth]})}""",
                        [case, decoder, rule],
                    )
                    assert len(got) == 40
                    for i, x in enumerate(r[decoder][ep]):
                        skip = r["review"]["reviews"] and (
                            rule == 2 or (rule == 1 and i == 39)
                        )
                        assert got[i] == [
                            "—" if skip else "Error" if isinstance(x, str) else str(x),
                            True,
                        ]
        assert not faults
        print("PASS", w)
        page.close()
    browser.close()
