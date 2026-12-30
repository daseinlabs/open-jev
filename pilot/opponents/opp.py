import json,glob,sys,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0,'/home/user/open-jev/pilot'); from robot_yesno import auc,balanced,cutoff
W='/tmp/work/'; F={}
for f in glob.glob(W+'feat*.npz'): F.update(np.load(f))
R=[r for r in json.load(open(W+'opp.json')) if r['id']+'|vm' in F]; Y=np.array([r['y'] for r in R],bool); part=np.array([r['part'] for r in R])
sim,fit,te=[np.flatnonzero(part==p) for p in('sim','fit','test')]
rng=np.random.default_rng(0)
def rep(n,pt,cut):
    y=Y[te]; b=[]; a,z=np.flatnonzero(y),np.flatnonzero(~y)
    for _ in range(2000):
        i=np.r_[rng.choice(a,len(a)),rng.choice(z,len(z))]; b.append((auc(pt[i],y[i]),balanced(pt[i],y[i],cut)))
    q=np.percentile(b,[2.5,97.5],axis=0); print(f'{n:42s} AUC {auc(pt,y):.3f} [{q[0,0]:.2f},{q[1,0]:.2f}]  acc {balanced(pt,y,cut):.1%} [{q[0,1]:.0%},{q[1,1]:.0%}]')
def vs(i):
    s=F[R[i]['id']+'|sig'].mean(0); t=F[R[i]['id']+'|txt']; s=s/np.linalg.norm(s); t=t/np.linalg.norm(t,axis=1,keepdims=True); d=t@s; return d[0]-d[1]
p=np.array([vs(i) for i in np.r_[fit,te]]); rep('vector search (SigLIP2, clip vs text)',p[len(fit):],cutoff(p[:len(fit)],Y[fit]))
mk=lambda: make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=3000,class_weight='balanced'))
for k in('vm','dino'):
    X=np.stack([F[r['id']+'|'+k].ravel() for r in R])
    m=mk().fit(X[sim],Y[sim]); rep(k+' classifier, 300 simulated clips',m.predict_proba(X[te])[:,1],cutoff(m.predict_proba(X[fit])[:,1],Y[fit]))
    m=mk().fit(X[fit],Y[fit]); rep(k+' classifier, 40 real clips',m.predict_proba(X[te])[:,1],.5)
    tr=np.r_[sim,fit]; m=mk().fit(X[tr],Y[tr]); rep(k+' classifier, simulated + 40 real',m.predict_proba(X[te])[:,1],.5)
    o=np.zeros(len(R))
    for s in range(5):
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(te,[R[i]['task']+str(R[i]['y']) for i in te]):
            m=mk().fit(X[np.r_[fit,te[a]]],Y[np.r_[fit,te[a]]]); o[te[b]]+=m.predict_proba(X[te[b]])[:,1]/5
    rep(k+' classifier, ~117 real clips, same tasks',o[te],.5)
T=np.array([r.get('task','') for r in R]); real=np.r_[fit,te]
for k in('vm','dino'):
    X=np.stack([F[r['id']+'|'+k].ravel() for r in R]); o=np.zeros(len(R))
    for t in sorted(set(T[te])):
        a,b=real[T[real]!=t],te[T[te]==t]; o[b]=mk().fit(X[a],Y[a]).predict_proba(X[b])[:,1]
    rep(k+' classifier, tested on a task it never saw',o[te],.5)
print('clips',len(sim),len(fit),len(te))
