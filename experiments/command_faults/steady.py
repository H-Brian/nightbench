"""Post-hoc diagnostic: remove the jump into a delay. Same thresholds."""
import numpy as np
from pilot import data, trials, scores, train, N, TEST, METHODS

print('dataset,method,lag,n,abrupt,already_delayed,abrupt_only,steady_only,abrupt_at_onset')
for k in [4,5,10]:
    fit,cal,test = data(k)
    scale,models = train(fit)
    labels,z = trials(cal,k,101,False)
    cut = {m:max(np.quantile(v[labels==l].max(axis=1),.95,method='higher')
                 for l in set(labels)) for m,v in scores(z,scale,models).items()}
    cut['five'] = 4
    labels,z = trials(test,k,TEST[0],True)
    raw = z[labels=='unchanged']
    batch = []
    for lag in (3,8):
        steady = raw.copy()
        # At t=24 the oldest input needed is t=8 (16 frames and one difference).
        steady[:,lag:,1] = raw[:,:-lag,1]
        abrupt = z[labels==f'late{lag}']
        assert np.array_equal(steady[:,N:],abrupt[:,N:])
        batch.extend([abrupt,steady])
    for m,v in scores(np.concatenate(batch),scale,models).items():
        flags = (v>cut[m]).reshape(2,2,len(raw),N)
        for lag,(a,b) in zip((3,8),flags):
            aa,bb = a.any(axis=1),b.any(axis=1)
            print(k,m,lag,len(raw),sum(aa),sum(bb),sum(aa & ~bb),sum(bb & ~aa),
                  sum(a[:,0]),sep=',')
