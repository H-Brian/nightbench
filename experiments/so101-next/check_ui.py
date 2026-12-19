"""Optional end-to-end browser test. Requires Playwright and Chromium."""

import os, csv, io, sys, json
from pathlib import Path
from playwright.sync_api import sync_playwright
from recommend import plan
from tempfile import TemporaryDirectory


def run():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Nightbench-Next.html")
    preview = src.name == "preview.html"
    errors = []
    requests = []
    with TemporaryDirectory() as d, sync_playwright() as pw:
        app = pw.chromium.launch(
            executable_path=os.environ.get("CHROME_BIN"),
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        page = app.new_page(accept_downloads=True)
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on(
            "request",
            lambda req: (
                requests.append(req.url)
                if not req.url.startswith(("file:", "blob:"))
                else None
            ),
        )
        page.set_default_timeout(15000)
        page.goto(src.absolute().as_uri())
        assert not errors, errors
        trials = json.loads(Path("choices.json").read_text())

        def js(s, *a):
            return page.evaluate(s, *a)

        def select(id, v):
            page.select_option("#" + id, str(v))

        def tab(id):
            page.click("[data-panel=" + id + "]")

        def fill(id, v):
            page.fill("#" + id, str(v))

        def click(id):
            page.click("#" + id)

        def txt(id):
            return page.locator("#" + id).inner_text()

        def download(id):
            with page.expect_download() as saved:
                click(id)
            dest = Path(d) / saved.value.suggested_filename
            saved.value.save_as(dest)
            return list(csv.DictReader(io.StringIO(dest.read_text())))

        for w in [320, 360, 390, 700, 721, 850, 1024, 1280]:
            page.set_viewport_size({"width": w, "height": 965})
            for section in ["planner", "evidence", "sources"]:
                tab(section)
                for opened in (True, False):
                    js(
                        'o=>document.querySelectorAll("details").forEach(t=>t.open=o)',
                        opened,
                    )
                    assert js("document.documentElement.scrollWidth") <= w, (section, w)
                if w in [390, 1280] and os.environ.get("CAPTURE"):
                    page.screenshot(path=f"{section}-{w}.png", full_page=True)
        tab("planner")
        assert len(page.locator(".task").all()) == 4
        assert [float(t["target_cm"]) for t in download("export")] == [
            16,
            23.8,
            31.7,
            39.5,
        ]
        click("gapbutton")
        assert [float(t["target_cm"]) for t in download("export")] == [
            39.5,
            23.2,
            16,
            37.3,
        ]
        page.locator('[data-id="0"]').click()
        fill("actual", "44")
        click("confirm")
        assert page.is_visible("#logerr")
        fill("actual", "39.3")
        click("confirm")
        assert (
            len(download("observations")) == 9
            and download("export")[0]["measured_cm"] == "39.3"
        )
        assert "23.2" in txt("distance")
        page.locator('[data-id="0"]').click()
        assert len(download("observations")) == 8
        click("clear")
        select("count", 1)
        click("generate")
        assert "27.8" in txt("distance")
        fill("points", "33, bad")
        click("generate")
        assert page.is_visible("#err") and page.is_disabled("#export")
        fill("points", "0 3 15 22.5 30 35 42")
        select("count", 12)
        select("method", "fixed")
        click("generate")
        assert len(download("export")) == 12
        fill("min", 40)
        click("generate")
        assert page.is_visible("#err")
        click("example")
        page.set_input_files("#csv", "example.csv")
        page.wait_for_function(
            'document.getElementById("badge").textContent==="Imported"'
        )
        click("generate")
        assert [float(t["target_cm"]) for t in download("export")] == [
            16,
            23.8,
            31.7,
            39.5,
        ]
        click("gapbutton")
        assert [float(t["target_cm"]) for t in download("export")] == [
            39.5,
            23.2,
            16,
            37.3,
        ]
        page.set_input_files(
            "#csv",
            {"name": "bad.csv", "mimeType": "text/csv", "buffer": b"a,b\n1,wrong\n"},
        )
        page.wait_for_selector("#err", state="visible")
        click("example")
        for i in range(4):
            page.locator('[data-id="' + str(i) + '"]').click()
            click("confirm")
        assert "Done" in txt("distance") and len(download("observations")) == 12
        for v in [
            [21.2, 21.2, 31.5],
            [],
            [1, 3, 5],
            list(range(17, 34)),
            [18.4, 23.3, 38.6],
        ]:
            for k in [1, 3, 4, 10]:
                for m in ["fixed", "gap"]:
                    a = js(
                        "([v,k,m])=>suggest(v,16,39.5,k,m).map(d=>d.target)", [v, k, m]
                    )
                    assert a == [r["target_cm"] for r in plan(v, 16, 39.5, k, m)]
        for name in trials:
            for i, task in enumerate(trials[name]):
                a = js(
                    "([i,b])=>{loadExample(i,b,'gap');return state.rows.map(d=>d.target)}",
                    [i, name == "archive"],
                )
                assert a == task["targets"]["gap"], (name, i, a, task["targets"])
        print(
            "Passed 8 widths, imports, downloads, validation, logging and undo, 40 plans and all 48 starter sets.",
            flush=True,
        )
        tab("evidence")
        if not preview:
            res = json.loads(Path("summary.json").read_text())
            for phase in ("exact", "archive", "noise"):
                select("phase", phase)
                for q in range(4):
                    select("criterion", q)
                    for m in ["before", "random", "fixed", "gap"]:
                        assert str(res[phase]["hits"][m][q]) + " / 1920" in txt("bars")
                    for k, stats in res[phase]["pairs"].items():
                        select("contrast", k)
                        assert (
                            abs(
                                float(txt("delta").splitlines()[0].replace("−", "-"))
                                - stats["delta"][q]
                            )
                            < 0.0051
                        )
                        boxes = page.locator(".box").all_inner_texts()
                        assert (
                            len(boxes) == 24
                            and sum(
                                int(t.splitlines()[-1].replace("−", "-")) for t in boxes
                            )
                            == stats["gains"][q] - stats["lost"][q]
                        )
                select("contrast", "gap-random")
                page.locator('[data-block="10"]').click()
                click("tryset")
                assert (
                    js("state.rows.map(t=>t.target)")
                    == trials["archive" if phase == "archive" else "new"][10][
                        "targets"
                    ]["gap"]
                )
                tab("evidence")
            print(
                "Passed 72 comparisons, cell counts, deep links to planner.", flush=True
            )
        assert not requests, requests
        assert not errors, errors
        app.close()


if __name__ == "__main__":
    run()
