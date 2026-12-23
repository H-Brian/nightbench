"""Reconstruct window overlap and count commands, including partially covered tails."""
import json
from pathlib import Path
import csv
from mask import plan

def recount():
    rows=list(csv.DictReader(open('coverage.csv')))
    assert len(rows)==48
    for name,stride in [('full',1),('quarter',4),('rotate',4)]:
        starts=total=kept=0
        for i,row in enumerate(rows):
            n=int(row['frames'])
            result=plan(n,10,stride,i%stride if name=='rotate' else 0)
            starts+=result['selected']
            total+=n
            kept+=result['commands_covered']
        print(name,starts,total,kept,starts*258*4)
        assert starts==json.loads(Path(name+'-11.json').read_text())['n']

if __name__=='__main__':
    recount()
