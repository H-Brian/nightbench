"""Run in experiments/motion_index. See VISION.md for inputs."""
import os
import subprocess
from pathlib import Path
from hashlib import sha256
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from real import load, unit

clips,pairs=load(10)
src,dst=pairs.T
rows=np.arange(len(src))

def extract():
    for path,digest in [
        ('front.mp4','be4326331ef7c94d7a6696b332ce8cac743c1ddd66ab624ec1f58645671cd013'),
        ('ep.parquet','57e34f0453b94a8acd91a90526281e85b616939366227d7ad8f517a81d247617'),
        ('net.onnx','c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f')]:
        assert sha256(Path(path).read_bytes()).hexdigest()==digest
    ids=[]
    key='videos/observation.images.front/'
    for i,r in enumerate(pq.read_table('ep.parquet').to_pylist()):
        a,b=[round(30*r[key+k+'_timestamp']) for k in ('from','to')]
        assert r['episode_index']==i and r[key+'file_index']==0
        assert b-a==len(clips[i])+50==r['length']
        ids.extend([a,b-51])
    assert len(ids)==len(set(ids))==600 and max(ids)<50299
    selected=set(ids)
    images={}
    cmd='ffmpeg -v error -threads 4 -i front.mp4 -filter_threads 1 -vf scale=224:224 -vsync 0 -pix_fmt rgb24 -f rawvideo -'
    size=224*224*3
    with subprocess.Popen(cmd.split(),stdout=subprocess.PIPE) as p:
        for i in range(50299):
            data=p.stdout.read(size)
            assert len(data)==size
            if i in selected:
                images[i]=np.frombuffer(data,np.uint8).reshape(224,224,3)
        assert not p.stdout.read() and p.wait()==0
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=2
    session=ort.InferenceSession('net.onnx',cfg,providers=['CPUExecutionProvider'])
    pixels,features=[],[]
    for i in ids:
        x=images[i]/255.
        pixels.append(x.reshape(16,14,16,14,3).mean(axis=(1,3)).flatten())
        z=(x-[.485,.456,.406])/[.229,.224,.225]
        inp=z.transpose(2,0,1)[None].astype('float32')
        features.append(session.run(None,{session.get_inputs()[0].name:inp})[0].flatten())
    np.savez('features.npz',rgb=pixels,ai=features)

if os.environ.get('USE_LOCAL_CACHE') != '1':
    extract()

def distance(a,b):
    return np.maximum(1-unit(a)@unit(b).T,1e-10)

def motion(w,seed=None):
    q=np.array([clips[i][-w:].flatten() for i in src])
    b=np.array([c[:w].flatten() for c in clips])
    if seed is not None:
        d=b.shape[1]
        u,r=np.linalg.qr(np.random.default_rng(seed).normal(size=(d,d)))
        rot=(u*np.sign(np.diag(r))).astype('float32')
        levels=np.array([-1.5104,-.4528,.4528,1.5104])/np.sqrt(d)
        code=np.searchsorted((levels[1:]+levels[:-1])/2,unit(b)@rot)
        b=(levels[code]@rot.T).astype('float32')
    return distance(q,b)

# Same gallery throughout. Split threshold selection by query parent.
import csv
with open('10.map',encoding='utf-8-sig') as f:
    parents={int(r['sub_episode']):int(r['source_episode']) for r in csv.DictReader(f)}
cal=np.array([parents[i]<20 for i in src])
test=~cal
assert cal.sum()==100 and test.sum()==150

def report(name,d):
    scores=d.copy()
    scores[rows,src]=np.inf
    def best(s):
        order=np.argsort(s,kind='stable')[:,:2]
        return order[:,0],s[rows,order[:,0]]/s[rows,order[:,1]]
    winner,ratio=best(scores)
    hit=winner==dst
    scores[rows,dst]=np.inf
    _,absent=best(scores)
    scores[np.array([parents[i] for i in src])[:,None]==np.array([parents[i] for i in range(300)])]=np.inf
    _,unrelated=best(scores)
    # Permit up to 5% false accepts on target-removed calibration queries.
    threshold=min(1.,np.sort(absent[cal])[5])
    for rule,t in [('half',.5),('cal',threshold)]:
        ok=(ratio<t)&test
        print(name,rule,round(t,7),hit[test].sum(),(ok&hit).sum(),(ok&~hit).sum(),
              (absent[test]<t).sum(),(unrelated[test]<t).sum(),sep=',')

print('method,rule,threshold,first,correct_accepted,wrong_accepted,target_missing,parent_missing')
visual={}
for key,x in np.load('features.npz').items():
    visual[key]=distance(x[1::2][src],x[::2])
    report(key,visual[key])
for name,m in [('endpoint',motion(1)),('float8',motion(8))]+[(f'rot{i}',motion(8,i)) for i in range(5)]:
    report(name,m)
    for key,v in visual.items():
        report(name+'_'+key,np.sqrt(m*v))
