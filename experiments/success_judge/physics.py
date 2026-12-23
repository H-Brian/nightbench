from run import *
import pymunk as p
rng=np.random.default_rng(789)
rows=[]
for i in range(1000):
    s=p.Space()
    s.gravity=(0,-9810)
    floor=p.Segment(s.static_body,(-500,0),(500,0),0)
    b=p.Body(1,p.moment_for_box(1,(20,20)))
    box=p.Poly.create_box(b,(20,20))
    floor.friction=box.friction=.8
    b.position=(rng.uniform(-16,16),40)
    b.angle=rng.uniform(-.3,.3)
    b.velocity=(rng.uniform(-50,50),0)
    s.add(b,box,floor)
    for j in range(240): s.step(1/240)
    assert b.velocity.length<.1 and abs(b.angular_velocity)<.01
    edge=max(abs(b.local_to_world(v).x) for v in box.get_vertices())-20
    a,h,l=rng.normal(size=3)
    rows.append([edge,abs(b.position.x+2*a),b.position.y-10+h,30+l])
d=pd.DataFrame(rows,columns=['overhang']+features)
d['score']=m.predict_proba(d[features])[:,1]
d.to_csv('drops.csv',index=False)
print(pd.crosstab(pd.cut(d.overhang,[-np.inf,0,3,np.inf]),d.score>.5))
