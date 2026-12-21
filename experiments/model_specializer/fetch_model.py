"""Retrieve exactly the pinned public checkpoint, then verify file bytes."""
import hashlib,json,sys,urllib.request
from pathlib import Path
m=json.loads(Path('sources.json').read_text())['model']
dest=Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
for file,want in m['sha256'].items():
 out=dest/file
 if not out.is_file() or hashlib.file_digest(out.open('rb'),'sha256').hexdigest()!=want:
  urllib.request.urlretrieve(f"https://huggingface.co/{m['id']}/resolve/{m['revision']}/{file}",out)
 with out.open('rb') as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==want,file
 print(file,'verified')
