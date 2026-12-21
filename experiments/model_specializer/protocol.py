"""Frozen, human-authored instructions. Four skills, split by entire template family."""
import json, random
from pathlib import Path

SKILLS = [(c,d) for c in ('red','blue') for d in ('left','right')]
# C/D = requested color/direction; O/P = the opposite.
TRAIN = [
 "Move the {c} block to the {d} marked area.",
 "Please put the {c} cube on the {d}.",
 "Slide {c} toward the {d} side.",
 "Push the {c} object into the {d} target.",
 "The goal is {c} on the {d}.",
 "Send {c} to {d}, leaving the other object alone.",
 "Leave {o} where it is; send {c} over to the {d}.",
 "Don't move {o}; push {c} to the {d}.",
 "Use the {c} cube, aiming for the {d}, not the {p}.",
 "The {p} target is wrong; put the {c} block in the {d} one.",
 "Neither {o} nor the {p} goal is wanted. Choose {c}, {d}.",
 "Rather than {o}, choose {c}; go {d}."
]
DEV = [
 "For this trial, place {c} in the {d} zone.",
 "Transfer the {c} piece to the {d} end.",
 "Keep the {o} piece stationary and move the {c} piece {d}.",
 "Avoid the {p} destination. Move {c} to {d}."
]
TEST = {
 "direct": [
 "Put {c} at the {d} marker.",
 "I want the {c} cube on the {d} side of the table.",
 "Move {c} over to the {d} goal.",
 "The {d} target needs the {c} block.",
 ],
 "paraphrase": [
 "Guide the {c} piece into the {d} zone.",
 "Could the {c} one end up at the {d} marker?",
 "The destination is {d}; the object is colored {c}.",
 "Get the {c} item across to the {d} end, please.",
 ],
 "contrast": [
 "The {o} cube is not the target object. Deliver the {c} cube to the {d}.",
 "The {c} piece must go {d}; leave {o} untouched.",
 "Use the {c} block at the {d} target, not the {p} target.",
 "Ignore {p}. Take {c} to the {d} marker.",
 ],
 "indirect": [
 "Leave the {o} block alone. Send the other block {d}.",
 "Take the cube that is not {o} and move it to the {d}.",
 "Move {c} to the side opposite {p}.",
 "Avoid the {p} goal, and use the cube that isn't {o}."
 ]
}

def make_rows():
 out=[]
 for split,groups in [('train',{'training':TRAIN}),('dev',{'development':DEV}),('test',TEST)]:
  for family,templates in groups.items():
   for n,template in enumerate(templates):
    for k,(c,d) in enumerate(SKILLS):
     o='blue' if c=='red' else 'red';p='right' if d=='left' else 'left'
     rid=f'{split}-{family}-{n}-{k}'
     order=list(range(4)); random.Random(rid).shuffle(order)
     out.append(dict(id=rid, split=split, family=family, template=template, text=template.format(c=c,d=d,o=o,p=p), goal=k, options=order))
 return out

def keyword_plan(text):
 """Conservative, no negation inference. Acts only when one color and one side occur,
 and neither mentioned word appears in a negated/indirect instruction."""
 import re
 t=text.lower()
 # Deliberately abstain on markers indicating contrast or exclusion, not infer intent.
 if re.search(r"\b(?:not|n't|avoid|ignore|opposite|other|rather|neither|wrong|leave|untouched|stationary)\b|n't",t):
  return None
 colors=set(re.findall(r'\b(?:red|blue)\b',t)); dirs=set(re.findall(r'\b(?:left|right)\b',t))
 if len(colors)==len(dirs)==1:return SKILLS.index((next(iter(colors)),next(iter(dirs))))
 return None

if __name__=='__main__':
 rows=make_rows()
 assert len({x['text'] for x in rows})==len(rows)
 assert not any(set(a['template'] for a in rows if a['split']==s1)&set(a['template'] for a in rows if a['split']==s2) for s1,s2 in [('train','dev'),('train','test'),('dev','test')])
 Path('protocol.json').write_text(json.dumps(rows,indent=2)+'\n')
 print({s:sum(r['split']==s for r in rows) for s in ['train','dev','test']})
