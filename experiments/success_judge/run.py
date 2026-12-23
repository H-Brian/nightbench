import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestClassifier
print(np.__version__,pd.__version__,sklearn.__version__)
e=pd.read_csv('episodes.csv')
for data,model,order in [('night','day','swapped'),('day','night','swapped'),('night','night','named'),('day','day','named')]:
    d=e.query("data==@data and model==@model and order==@order and input=='video'")
    assert len(d)==10
    print(data,model,[(d.first_signal<=d.first_reference-k).sum() for k in [10,20,30,40]])
def scenes(start,n,kinds):
    rows=[]
    for seed in range(start,start+n):
        r=np.random.default_rng(seed)
        good=r.uniform(-9,9)
        side=r.choice([-1,1])
        miss=side*r.uniform(10.1,13)
        initial=r.uniform(-90,-50)
        noise=r.normal(size=3)
        for kind in kinds:
            x=dict(miss=miss,far=side*r.uniform(25,45),failed=initial).get(kind,good)
            held=kind=='held'
            z=5 if held else 0
            peak=0 if kind=='failed' else 30
            # exact scripted state: initial, lift, transit, last three samples
            path=[(initial,0,0),(initial,peak,int(peak>0)),(x,peak,int(peak>0))]+[(x,z,int(held))]*3
            y=int(any(h>=20 and grip for _,h,grip in path) and
                  all(a-10>=-20 and a+10<=20 and h==0 and not grip for a,h,grip in path[-3:]))
            assert y==(kind=='placed')
            rows.append([seed,kind,x,z,peak,int(held),abs(x+noise[0]*2),z+noise[1],peak+noise[2],y])
    return pd.DataFrame(rows,columns='seed kind x z peak held offset_obs height_obs lift_obs truth'.split())
test=scenes(5000,500,['placed','held','miss','failed'])
for name,kinds,features in [('easy',['placed','far','failed'],['offset_obs','height_obs','lift_obs']),
                            ('hard_xy',['placed','held','miss','failed'],['offset_obs']),
                            ('hard',['placed','held','miss','failed'],['offset_obs','height_obs','lift_obs'])]:
    train=scenes(0,1000,kinds)
    assert set(train.seed).isdisjoint(test.seed)
    m=RandomForestClassifier(n_estimators=100,min_samples_leaf=8,random_state=42).fit(train[features],train.truth)
    test[name]=m.predict_proba(test[features])[:,1]
    test[name+'_yes']=(test[name]>.5).astype(int)
assert test.query("kind=='held'").hard_xy.tolist()==test.query("kind=='placed'").hard_xy.tolist()
print(test.groupby('kind')[['truth','easy_yes','hard_xy_yes','hard_yes']].sum())
test.to_csv('predictions.csv',index=False)
cal=scenes(2000,500,['placed','held','miss','failed'])
threshold=np.quantile(m.predict_proba(cal.loc[cal.truth==1,features])[:,1],.05)
print(threshold,test.hard.gt(threshold).groupby(test.kind).sum())
