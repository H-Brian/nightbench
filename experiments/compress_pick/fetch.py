import json,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
meta=json.load(open('../review_timing/pens-source.json'))
def get(f):
    dest=Path('cache')/f['path']
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        subprocess.run(['curl','-fsSL','--retry','2',f"https://huggingface.co/datasets/{meta['id']}/resolve/{meta['revision']}/{f['path']}",'-o',str(dest)],check=True)
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==f['sha256']
with ThreadPoolExecutor(5) as pool:
    list(pool.map(get,meta['files']))
