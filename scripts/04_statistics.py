import pandas as pd, numpy as np, json, os, glob
from scipy.stats import binom
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, precision_recall_fscore_support, confusion_matrix
BASE='results'
D=BASE+'/mcnemar_tahminler'
MODELS=['DenseNet121','InceptionResNetV2','InceptionV3','ResNet152V2']
MODES=['WOA','random','default']
CL=['Bladder Cancer','Breast Cancer','Lung Cancer','Prostate Cancer','Stomach Cancer']
SHORT=[c.split()[0] for c in CL]
P={}
for m in MODELS:
    for mo in MODES:
        p=pd.read_csv(f'{D}/pred_{m}_{mo}.csv')
        p['name']=p.filepath.str.replace('\\','/').str.split('/').str[-1]
        p['key']=p.true_label+'|'+p.name
        P[(m,mo)]=p.sort_values('key').reset_index(drop=True)
ref=P[(MODELS[0],'WOA')]
for k,p in P.items():
    assert len(p)==531 and (p.key.values==ref.key.values).all(), k
    assert p.filepath.is_unique
    assert list(p.columns[7:12])==['prob_'+c for c in CL]
    # prob/pred consistency
    pr=p[['prob_'+c for c in CL]].values
    assert (pr.argmax(1)==p.pred_idx.values).all(), k
    assert ((p.true_idx.values==p.pred_idx.values).astype(int)==p.correct.values).all()
folds_same={k:(p.fold.values==ref.fold.values).all() for k,p in P.items()}

def wilson(k,n,z=1.96):
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; mg=z/den*np.sqrt(p*(1-p)/n+z*z/(4*n*n)); return c-mg,c+mg
def hm_ci(a,npos,nneg):
    q1=a/(2-a); q2=2*a*a/(1+a)
    se=np.sqrt((a*(1-a)+(npos-1)*(q1-a*a)+(nneg-1)*(q2-a*a))/(npos*nneg))
    return max(0,a-1.96*se),min(1,a+1.96*se)
def summarize(p):
    y=p.true_idx.values; yh=p.pred_idx.values; pr=p[['prob_'+c for c in CL]].values; N=len(y)
    k=int((y==yh).sum()); lo,hi=wilson(k,N)
    t2=int(sum(y[i] in np.argsort(pr[i])[-2:] for i in range(N))); t2lo,t2hi=wilson(t2,N)
    pm,rm,fm,_=precision_recall_fscore_support(y,yh,average='macro',zero_division=0)
    pw,rw,fw,_=precision_recall_fscore_support(y,yh,average='weighted',zero_division=0)
    pc,rc,fc,sc=precision_recall_fscore_support(y,yh,labels=range(5),zero_division=0)
    aucs=[]
    for i in range(5):
        a=roc_auc_score((y==i).astype(int),pr[:,i]); n1=int((y==i).sum()); l,h=hm_ci(a,n1,N-n1)
        aucs.append(dict(auc=a,lo=l,hi=h))
    fa=[p[p.fold==f].correct.mean() for f in sorted(p.fold.unique())]
    return dict(N=N,acc=k/N,acc_lo=lo,acc_hi=hi,bal=balanced_accuracy_score(y,yh),top2=t2/N,t2lo=t2lo,t2hi=t2hi,
      prec=pm,rec=rm,f1=fm,precw=pw,recw=rw,f1w=fw,macro_auc=float(np.mean([a['auc'] for a in aucs])),
      fold_mean=float(np.mean(fa)),fold_sd=float(np.std(fa,ddof=1)),fold_accs=fa,
      cls=[dict(p=pc[i],r=rc[i],f=fc[i],n=int(sc[i]),**aucs[i]) for i in range(5)],
      cm=confusion_matrix(y,yh,labels=range(5)).tolist())
S={f'{m}|{mo}':summarize(P[(m,mo)]) for m in MODELS for mo in MODES}
def mcn(a,b):
    ca=P[a].correct.values; cb=P[b].correct.values
    n01=int(((ca==1)&(cb==0)).sum()); n10=int(((ca==0)&(cb==1)).sum()); n=n01+n10
    p=1.0 if n==0 else min(1.0,2*binom.cdf(min(n01,n10),n,0.5))
    return n01,n10,p
def holm(ps):
    o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
    for r,i in enumerate(o):
        run=max(run,(m-r)*ps[i]); adj[i]=min(1,run)
    return adj
# family 1: 4 models (WOA)
pairs=[(MODELS[i],MODELS[j]) for i in range(4) for j in range(i+1,4)]
r=[mcn((a,'WOA'),(b,'WOA')) for a,b in pairs]; adj=holm([x[2] for x in r])
M1=[dict(a=a,b=b,n01=x[0],n10=x[1],p=x[2],padj=float(q)) for (a,b),x,q in zip(pairs,r,adj)]
# family 2: WOA vs random, WOA vs default per model (8 tests)
pp=[(m,mo) for m in MODELS for mo in ['random','default']]
r=[mcn((m,'WOA'),(m,mo)) for m,mo in pp]; adj=holm([x[2] for x in r])
M2=[dict(model=m,vs=mo,n01=x[0],n10=x[1],p=x[2],padj=float(q)) for (m,mo),x,q in zip(pp,r,adj)]
out=dict(S=S,M1=M1,M2=M2,folds_same={f'{k[0]}|{k[1]}':bool(v) for k,v in folds_same.items()})
json.dump(out,open('results/summary_statistics.json','w'),indent=1)
if __name__=='__main__':
    for k,s in S.items(): print(f"{k:28s} acc={s['acc']:.4f} [{s['acc_lo']:.3f},{s['acc_hi']:.3f}] bal={s['bal']:.3f} top2={s['top2']:.3f} P={s['prec']:.3f} R={s['rec']:.3f} F1={s['f1']:.3f} AUC={s['macro_auc']:.3f} fold={s['fold_mean']:.3f}±{s['fold_sd']:.3f}")
    print(out['folds_same'])
    for x in M1: print(x)
    for x in M2: print(x)
