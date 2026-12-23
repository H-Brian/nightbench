"""Run with python pilot.py data.parquet. All scores use full precision queries."""
import hashlib
import sys
import time
import numpy as np
import pyarrow.parquet as pq

start = time.perf_counter()
path = sys.argv[1]
assert hashlib.sha256(open(path, 'rb').read()).hexdigest() == '9abc0431f12d10c33b5b37b1bf1e6e557c8ae1c8c29fb86658969e48fcbbbf01'
t = pq.read_table(path)
ids = t['episode_index'].to_numpy()
x = np.column_stack([np.stack(t[k].to_pylist()) for k in ('observation.state','action')])
assert np.isfinite(x).all() and len(x) == 25650
assert np.array_equal(np.unique(ids), np.arange(206))

# Each feature is a translation-invariant 32-frame motion signature.
def signature(a):
    a = (a - a.mean(axis=0)).flatten()
    return a / max(np.linalg.norm(a), 1e-8)

bank, owners, queries = [], [], []
for i in range(206):
    a = x[ids == i]
    assert np.array_equal(t['frame_index'].to_numpy()[ids == i], np.arange(len(a)))
    for j in range(0, len(a)-31, 4):
        bank.append(signature(a[j:j+32]))
        owners.append(i)
    # One held-out start per episode, halfway between two indexed starts.
    j = 4*((len(a)-36)//8)+2
    assert j >= 2 and j+34 <= len(a)
    queries.append(signature(a[j:j+32]))

bank, queries, owners = map(np.array, (bank, queries, owners))
assert np.allclose(np.linalg.norm(bank,axis=1),1)
print('windows',len(bank),'queries',len(queries))
print('method,top1,top5,wrong_source_at_095,correct_at_095,incorrect_at_095')
def score(name, decoded):
    decoded = decoded / np.linalg.norm(decoded,axis=1,keepdims=True)
    similarities = queries @ decoded.T
    per_source = np.maximum.reduceat(similarities, np.flatnonzero(np.r_[True,np.diff(owners)!=0]),axis=1)
    order = np.argsort(-per_source,kind='stable')
    truth = np.arange(len(queries))
    hit = order[:,0] == truth
    top5 = (order[:,:5] == truth[:,None]).any(axis=1)
    accepted = per_source.max(axis=1) >= .95
    # Leave the actual source out. Count unrelated queries exceeding threshold.
    np.fill_diagonal(per_source,-np.inf)
    print(name,hit.sum(),top5.sum(),(per_source.max(axis=1)>=.95).sum(),
          (hit & accepted).sum(),(~hit & accepted).sum(),sep=',')

score('float32',bank)
# Follow-up control preserving absolute workspace location.
def absolute(a):
    v = (a-256.).flatten()
    return v / max(np.linalg.norm(v),1e-8)

original_queries = queries
raw = []
locations = []
for i in range(206):
    a = x[ids == i]
    raw.extend(absolute(a[j:j+32]) for j in range(0,len(a)-31,4))
    j = 4*((len(a)-36)//8)+2
    locations.append(absolute(a[j:j+32]))
queries = np.array(locations)
score("absolute32",np.array(raw))
queries = original_queries
# Four equally spaced levels, plus Gaussian Lloyd-Max reference levels.
def quant(a,levels):
    levels = np.array(levels,dtype=np.float32)/np.sqrt(128.)
    codes = np.searchsorted((levels[:-1]+levels[1:])/2,a).astype(np.uint8)
    packed = np.packbits(((codes[:,:,None] >> [1,0]) & 1).astype('uint8').reshape(len(a),-1),axis=1)
    assert packed.shape == (len(a),32)
    recovered = np.unpackbits(packed,axis=1).reshape(len(a),128,2) @ np.array([2,1])
    assert np.array_equal(codes,recovered)
    return levels[recovered]

levels = [-1.5104,-.4528,.4528,1.5104]
score('uniform2',quant(bank,[-1.5,-.5,.5,1.5]))
score('scalar2',quant(bank,levels))
for seed in range(5):
    q,r = np.linalg.qr(np.random.default_rng(seed).normal(size=(128,128)))
    rotation = (q*np.sign(np.diag(r))).astype('float32')
    score('rotation2_'+str(seed),quant(bank@rotation,levels)@rotation.T)
queries,bank = np.array(locations),np.array(raw)
score('absolute_uniform2',quant(bank,[-1.5,-.5,.5,1.5]))
for seed in range(5):
    q,r = np.linalg.qr(np.random.default_rng(seed).normal(size=(128,128)))
    rotation = (q*np.sign(np.diag(r))).astype('float32')
    score('absolute_rotation2_'+str(seed),quant(bank@rotation,levels)@rotation.T)
print('seconds',round(time.perf_counter()-start,3),file=sys.stderr)
