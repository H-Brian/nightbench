"""Fresh positions on a second deterministic seed range; same frozen fixture/check."""
import json
from pathlib import Path
import study
study.SEEDS=list(range(50,60))
rows,renderer=study.run()
summary={truth:study.summarize(rows,truth) for truth in ['fixed_planar','relative_planar','fixed_resting_height_proxy']}
by={c:{t:study.summarize([x for x in rows if x['condition']==c],t) for t in summary} for c in study.CONDITIONS}
Path('replicate.json').write_text(json.dumps(dict(summary=summary,by_condition=by,renderer=renderer,seeds=study.SEEDS),indent=2,allow_nan=False)+'\n')
print(json.dumps(summary,indent=2))
