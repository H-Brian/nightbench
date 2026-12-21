"""Audit saved outputs only. Recompute goal scoring from initial/final positions."""
import json
from pathlib import Path
from collections import Counter
from protocol import SKILLS,make_rows
METHODS=['plain','optimized','adapted','partial_tuned','tfidf','rule','hybrid','agreement_only']
def success(t,goal,target,tol):
 import math
 c,d=SKILLS[goal];i=0 if c=='red' else 1;sgn=-1 if d=='left' else 1
 a=t['initial'];b=t['final']
 return bool(t['valid'] and abs(b[i][0]-sgn*target)<=tol and abs(b[i][1]-a[i][1])<=.035 and abs(b[i][2]-.025)<=.035 and math.dist(a[1-i],b[1-i])<=.025)
def read(p):
 path=Path(p)
 if path.exists():return json.loads(path.read_text())
 import gzip
 with gzip.open(str(path)+'.gz','rt') as f:return json.load(f)
def main():
 protocol=read('protocol.json');assert protocol==make_rows()
 l=read('language-results.json');a=read('adapt-results.json');s=read('simulation-results.json')
 test={r['id']:r for r in protocol if r['split']=='test'}
 assert len(test)==64
 assert {r['id'] for r in l['test']}==set(test)=={r['id'] for r in a['test']}
 candidates={r['id']:{**r,**next(z for z in a['test'] if z['id']==r['id'])} for r in l['test']}
 cases={}
 for r in s['scenes']:
  key=(r['id'],r['blocked']);assert key not in cases;cases[key]=r
  assert r['goal']==test[r['id']]['goal'];assert sorted(t['skill'] for t in r['options'])==list(range(4))
  for t in r['options']:
   assert t['requested_success']==success(t,r['goal'],s['target_m'],s['tolerance_m'])
   assert t['selected_success']==success(t,t['skill'],s['target_m'],s['tolerance_m'])
 assert sum(not b for _,b in cases)==64 and sum(b for _,b in cases)==16
 out={}
 for m in METHODS:
  chosen=[(r,candidates[r['id']][m]) for r in s['scenes']]
  assert all(p is None or p in range(4) for _,p in chosen)
  families={}
  for f in sorted({r['family'] for r in test.values()}):
   rr=[r for r in candidates.values() if r['family']==f]
   families[f]=dict(n=len(rr),chosen=sum(r[m] is not None for r in rr),correct=sum(r[m]==r['goal'] for r in rr))
  cat={}
  for blocked in [False,True]:
   rows=[(r,p) for r,p in chosen if r['blocked']==blocked]
   n=len(rows);attempts=sum(p is not None for _,p in rows)
   successes=0;selected_success=0;false_selected=0
   for r,p in rows:
    if p is None:continue
    t=r['options'][p];req=success(t,r['goal'],s['target_m'],s['tolerance_m']);sel=success(t,p,s['target_m'],s['tolerance_m'])
    successes+=req;selected_success+=sel;false_selected+=sel and not req
   cat['barrier' if blocked else 'normal']=dict(n=n,attempted=attempts,requested_success=successes,selected_skill_success=selected_success,
        selected_skill_pass_but_requested_failure=false_selected,controller_returned_but_requested_failure=attempts-successes)
  out[m]=dict(families=families,**cat)
 oracle={str(b):sum(r['options'][r['goal']]['requested_success'] for r in s['scenes'] if r['blocked']==b) for b in [False,True]}
 summary=dict(test_instructions=len(test),physics_rollouts=4*len(cases),oracle=oracle,methods=out)
 Path('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 for m,r in out.items(): print(m,r['normal'],r['barrier'])
 print('Independent arithmetic recount PASS')
if __name__=='__main__':main()
