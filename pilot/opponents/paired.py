import json
src=open('/tmp/work/opp.py').read()
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(src)   # leaves p (vector), R, Y, fit, te, mk, F, T, real
import warnings
V=dict(zip([R[i]['id'] for i in np.r_[fit,te]],p)); yf,yt=Y[fit],Y[te]; ids=[R[i]['id'] for i in te]
P={l.split()[0]:list(map(float,l.split()[1:])) for l in open('/home/user/open-jev/demo/robot_p_yes.txt')}
say={}
for n,k in(('base',0),('ours',1)):
    c=cutoff(np.array([P[R[i]['id']][k] for i in fit]),yf); say[n]=np.array([P[i][k] for i in ids])>=c; print(n,'cutoff',round(c,3))
c=cutoff(np.array([V[R[i]['id']] for i in fit]),yf); say['vector']=np.array([V[i] for i in ids])>=c
X=np.stack([F[r['id']+'|vm'].ravel() for r in R]); o=np.zeros(len(R)); k=np.zeros(len(R))
for t in sorted(set(T[te])):
    a,b=real[T[real]!=t],te[T[te]==t]; o[b]=mk().fit(X[a],Y[a]).predict_proba(X[b])[:,1]
for s in range(5):
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(te,[R[i]['task']+str(R[i]['y']) for i in te]):
        k[te[b]]+=mk().fit(X[np.r_[fit,te[a]]],Y[np.r_[fit,te[a]]]).predict_proba(X[te[b]])[:,1]/5
say['classifier_new']=o[te]>=.5; say['classifier']=k[te]>=.5
ba=lambda s,i:((s[i]==yt[i])[yt[i]].mean()+(s[i]==yt[i])[~yt[i]].mean())/2
al=np.arange(96); rng=np.random.default_rng(0); S,N=np.flatnonzero(yt),np.flatnonzero(~yt)
bs=[np.r_[rng.choice(S,48),rng.choice(N,48)] for _ in range(4000)]
for n in say: print(n,round(ba(say[n],al),4))
for a in('ours','base'):
    for b in('vector','classifier_new','classifier'):
        print(a,'minus',b,round(ba(say[a],al)-ba(say[b],al),3),np.percentile([ba(say[a],i)-ba(say[b],i) for i in bs],[2.5,97.5]).round(3))
for t in sorted(set(T[te])): print(t,{n:round(float((say[n]==yt)[T[te]==t].mean()),2) for n in say})
json.dump([dict(id=i,success=bool(y),task=R[j]['task'],q=R[j]['q'],p={'base':P[i][0],'ours':P[i][1]},say={n:bool(say[n][m]) for n in say}) for m,(i,y,j) in enumerate(zip(ids,yt,te))],open('/home/user/open-jev/demo/robot_results.json','w'),indent=0)
