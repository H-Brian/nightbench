"""SO-101 command fault pilot. Run from experiments/command_faults."""
import csv
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
from aeon.anomaly_detection.collection import ROCKAD
from numpy.lib.stride_tricks import sliding_window_view as windows
from scipy.spatial.distance import cdist

PINS = {p['file']: p for p in json.loads(Path('../../examples/continuity.json').read_text())}
N, W = 24, 16
TEST = [20261223, 73, 991]
CONTROLS = ['unchanged', 'pause', 'tail']
FAULTS = ['freeze', 'late3', 'late8']
METHODS = ['five', 'repeat', 'moving_repeat', 'lag', 'tracking', 'rockad', 'random_adapt']


def get(name):
    pin = PINS[name]
    path = Path('cache') / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(pin['url'], timeout=120) as r:
            data = r.read(25_000_000)
        assert hashlib.sha256(data).hexdigest() == pin['sha256']
        path.write_bytes(data)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pin['sha256']
    return path


def data(k):
    t = pq.read_table(get(f'{k}.parquet'))
    cols = [np.stack(t[key].to_pylist()) for key in ('observation.state', 'action')]
    assert cols[0].shape == cols[1].shape
    x = np.stack(cols, axis=1).astype(float)
    assert np.isfinite(x).all()
    ids = t['episode_index'].to_numpy()
    times = t['timestamp'].to_numpy()
    frames = t['frame_index'].to_numpy()
    names = ('sub_episode','source_episode','source_start','source_end') if k == 10 else (
        'episode_index','parent_episode_index','source_start_frame','source_end_frame_exclusive')
    out = {}
    seen = set()
    with get(f'{k}.map').open(encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            i, parent, a, b = [int(r[key]) for key in names]
            assert i not in seen
            seen.add(i)
            mask = ids == i
            clip = x[mask]
            assert np.array_equal(frames[mask], np.arange(len(clip)))
            assert np.allclose(np.diff(times[mask]), 1/30, atol=1e-5)
            core = b-a
            if k == 10:
                assert len(clip)-core == int(r['hold_frames']) == 50
                assert (clip[core:] == clip[core-1]).all()
            else:
                assert len(clip) == core
            if core >= 64:
                out.setdefault(parent, []).append((i, clip[:core], clip[core:]))
    assert seen == set(ids)
    p = sorted(out)
    assert len(p) == (50 if k == 10 else 12)
    a,b = (15,25) if k == 10 else (4,7)
    groups = [p[:a],p[a:b],p[b:]]
    assert len(set().union(*groups)) == sum(map(len, groups))
    return [sorted(item for j in group for item in out[j]) for group in groups]


def trials(items, k, seed, faults):
    labels, segments = [], []
    for i,x,pad in items:
        j = np.random.default_rng([seed,k,i]).integers(N,len(x)-N+1)
        raw = x[j-N:j+N]
        for label in CONTROLS + (FAULTS if faults else []):
            z = raw.copy()
            if label == 'tail':
                if not len(pad):
                    continue
                z = np.concatenate([x[-N:],pad[:N]])
            if label == 'pause':
                z[N:] = z[N-1]
            if label == 'freeze':
                z[N:,1] = z[N-1,1]
            if label.startswith('late'):
                lag = int(label[-1])
                z[N:,1] = raw[N-lag:2*N-lag,1]
            if label in FAULTS:
                assert np.array_equal(z[:,0],raw[:,0])
                assert np.array_equal(z[:N],raw[:N])
            segments.append(z)
            labels.append(label)
    return np.array(labels),np.array(segments)


def rms(x):
    return np.sqrt(np.mean(x*x,axis=-1))


def features(batch):
    s,a = batch[:,:,0],batch[:,:,1]
    ds,da = [np.diff(x,axis=1,prepend=x[:,:1]) for x in (s,a)]
    return np.stack([rms(ds),rms(da),rms(ds-da),rms(s-a)],axis=1)


def simple(z):
    s,a = z[:,:,0],z[:,:,1]
    same = (np.diff(a,axis=1)==0).all(axis=-1)
    repeated = np.arange(1,2*N)-np.maximum.accumulate(
        np.where(same,0,np.arange(1,2*N)),axis=1)
    run = repeated[:,-N:]
    movement = rms(s[:,N:]-s[:,N-5:-5])
    # Does an older state explain the current command better?
    errors = [rms(a[:,N-3:]-s[:,N-3-j:2*N-j]) for j in range(9)]
    smooth = [windows(x,4,axis=1).mean(axis=-1) for x in errors]
    return dict(five=run,repeat=run,moving_repeat=movement*(run>=5),
                lag=smooth[0]-np.min(smooth[1:],axis=0),tracking=smooth[0])


class Adapt:
    """Independent small RandomAD-inspired implementation. See README."""
    def responses(self,x):
        # One channel per kernel. The same filters apply to every series.
        v = windows(x,9,axis=2)[:,self.channels]
        return np.einsum('nfij,fj->nfi',v,self.kernels)

    def transform(self,x):
        return (self.responses(x)>self.bias[None,:,None]).sum(axis=2)

    def fit(self,x):
        rng = np.random.default_rng(812)
        indices = list(itertools.combinations(range(9),3))
        self.channels = rng.integers(4,size=len(indices))
        self.kernels = -np.ones((len(indices),9))
        for row,ix in zip(self.kernels,indices):
            row[list(ix)] = 2
        self.bias = np.array([np.quantile(v,rng.uniform(.1,.9))
                              for v in self.responses(x).transpose(1,0,2)])
        f = self.transform(x).T
        def entropy(v):
            p = np.bincount(v)/len(v)
            return -np.sum(p[p>0]*np.log(p[p>0]))
        h = np.array([entropy(a) for a in f])
        mi = np.array([sum(h[i]+h[j]-entropy(a*9+b)
                           for j,b in enumerate(f) if i!=j)/(len(f)-1)
                       for i,a in enumerate(f)])
        self.keep = np.argsort(mi-.1*h,kind='stable')[-42:]
        self.bank = f[self.keep].T
        return self

    def predict(self,x):
        d = cdist(self.transform(x)[:,self.keep],self.bank)
        return np.partition(d,4,axis=1)[:,:5].mean(axis=1)/8


def inputs(x,scale):
    v = windows(features(x)/scale,W,axis=2)[:,:,-N:,:]
    return v.transpose(0,2,1,3).reshape(-1,4,W).copy()


def train(items):
    f = [features(x[None])[0] for _,x,_ in items]
    scale = np.maximum(np.hstack(f).std(axis=1),1e-6)[None,:,None]
    bank = np.concatenate([windows(x/scale[0],W,axis=1)[:,1::8].transpose(1,0,2)
                           for x in f])
    models = dict(rockad=ROCKAD(n_estimators=3,n_kernels=64,n_neighbors=5,
                               power_transform=False,random_state=812,n_jobs=1),
                  random_adapt=Adapt())
    for m in models.values():
        m.fit(bank)
    return scale,models


def scores(z,scale,models):
    result = simple(z)
    x = inputs(z,scale)
    for name,model in models.items():
        result[name] = model.predict(x).reshape(len(z),N)
    assert all(np.isfinite(v).all() and v.shape==(len(z),N) for v in result.values())
    return result


def evaluate():
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['seed','dataset','method','condition','threshold','n','alerts',
                     'additional','median_offset_frames','first_offset_histogram_0_to_23'])
    pooled = {}
    for k in [4,5,10]:
        fit,cal,test = data(k)
        print(k,'fit, calibration, test clips:',len(fit),len(cal),len(test),file=sys.stderr)
        scale,models = train(fit)
        labels,z = trials(cal,k,101,False)
        baseline = scores(z,scale,models)
        cut = {m:max(np.quantile(v[labels==l].max(axis=1),.95,method='higher')
                     for l in set(labels)) for m,v in baseline.items()}
        cut['five'] = 4
        # Verify the first twelve outputs are unchanged by future perturbation.
        altered = z.copy()
        altered[:,N+12:] += 10
        for name,v in scores(altered,scale,models).items():
            np.testing.assert_allclose(v[:,:12],baseline[name][:,:12],atol=1e-7)
        for seed in TEST:
            labels,z = trials(test,k,seed,True)
            if seed == TEST[0]:
                for name,fn in [('simple',lambda: simple(z))]+[
                    (m,lambda model=model: model.predict(inputs(z,scale))) for m,model in models.items()]:
                    start = time.perf_counter()
                    fn()
                    print(k,name,len(z)*N,'scores',round(time.perf_counter()-start,4),'s',file=sys.stderr)
            for m,v in scores(z,scale,models).items():
                alert = v>cut[m]
                orig = alert[labels=='unchanged'].any(axis=1)
                for label in CONTROLS+FAULTS:
                    a = alert[labels==label]
                    if not len(a):
                        continue
                    hits = a.any(axis=1)
                    delay = a.argmax(axis=1)[hits]
                    add = int(sum(hits & ~orig)) if label in FAULTS else ''
                    writer.writerow([seed,k,m,label,round(float(cut[m]),6),len(a),sum(hits),
                                     add,np.median(delay) if len(delay) else '',
                                     ' '.join(map(str,np.bincount(delay,minlength=N)))])
                    pooled.setdefault((seed,m,label),[]).append((len(a),delay,add))
    for (seed,m,label),groups in pooled.items():
        n = sum(g[0] for g in groups)
        d = np.concatenate([g[1] for g in groups])
        add = sum(g[2] for g in groups) if label in FAULTS else ''
        writer.writerow([seed,'all',m,label,'',n,len(d),add,np.median(d) if len(d) else '',
                         ' '.join(map(str,np.bincount(d,minlength=N)))])


if __name__ == '__main__':
    evaluate()
