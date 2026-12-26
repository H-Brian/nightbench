"""Copy the canonical diagnostic to an unpacked Rumi website and static HF Space.
Run from a checked-out release; preserves the Space's surrounding interactive demos.
"""
from pathlib import Path
import argparse
import re
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--website', type=Path, required=True, help='Website webroot (contains diagnose/)')
parser.add_argument('--space', type=Path, required=True, help='Space directory (contains nb-app.js)')
args = parser.parse_args()
source = Path(__file__).resolve().parent
for name in ('app.js', 'engine.js', 'share.js', 'hub.js', 'parquet.js', 'worker.js', 'style.css', 'example.json', 'index.html', 'NOTICE.txt'):
    shutil.copyfile(source / name, args.website / 'diagnose' / name)
# Space has another tool calling parquet.js. Both use the same vendored library.
shutil.copyfile(source / 'parquet.js', args.space / 'parquet.js')
for name in ('app.js', 'engine.js', 'share.js', 'hub.js', 'worker.js', 'style.css', 'example.json', 'NOTICE.txt'):
    content = (source / name).read_text()
    for original in ('app.js', 'engine.js', 'share.js', 'hub.js', 'worker.js', 'example.json'):
        content = content.replace("'" + original + "'", "'nb-" + original + "'").replace("'./" + original + "'", "'./nb-" + original + "'")
    (args.space / ('nb-' + name)).write_text(content)
(args.space / 'nb-parquet.js').unlink(missing_ok=True)
page = (source / 'index.html').read_text()
form = page[page.index('<form>'):page.index('<footer>')]
# Fragment includes the report section, not the canonical site's own header.
form = re.sub(r'href="/(?!/)', 'target="_blank" rel="noopener noreferrer" href="https://rumirobotics.com/', form)
space = (args.space / 'index.html').read_text()
start = space.index('<form>')
end = space.index('</section>', space.index('<section id="report"')) + len('</section>')
space = space[:start] + form.strip() + space[end:]
(args.space / 'index.html').write_text(space)
