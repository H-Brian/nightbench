"""Download only resolved public files, check pinned size/hash, never archive data."""
import argparse, concurrent.futures, hashlib, json
from pathlib import Path
from urllib.request import urlopen
import shutil

def fetch(manifest, root):
    spec=json.loads(manifest.read_text())
    def one(kv):
        path,(size,want)=kv
        assert path.startswith(("videos/","meta/","data/","README.md")) and ".." not in Path(path).parts
        dest=root/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            with urlopen(f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{path}", timeout=90) as src, dest.open("xb") as target:
                shutil.copyfileobj(src,target)
        with dest.open("rb") as f:
            assert dest.stat().st_size==size and hashlib.file_digest(f,"sha256").hexdigest()==want,path
        return path
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:
        print(list(e.map(one,spec["files"].items())),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("root",type=Path)
    a=p.parse_args();fetch(a.manifest,a.root)
