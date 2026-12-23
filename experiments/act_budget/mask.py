"""Read-only, standard-library start-index planner for fixed-length action chunks."""
import argparse,json

def plan(length,horizon=10,stride=4,offset=0):
    if min(length,horizon,stride)<1 or not 0<=offset<stride:
        raise ValueError('positive length, horizon, stride and 0 <= offset < stride required')
    possible=max(0,length-horizon+1)
    starts=list(range(offset,possible,stride))
    covered=0 if not starts else horizon+(len(starts)-1)*min(stride,horizon)
    return dict(length=length,possible=possible,selected=len(starts),commands_covered=covered,
                uncovered=length-covered,starts=starts)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('length',nargs='+',type=int)
    p.add_argument('--horizon',type=int,default=10)
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--rotate',action='store_true')
    a=p.parse_args()
    for i,n in enumerate(a.length):
        print(json.dumps(dict(episode=i,**plan(n,a.horizon,a.stride,i%a.stride if a.rotate else 0))))
