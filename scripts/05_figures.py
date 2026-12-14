import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
R=json.load(open('results/summary_statistics.json'))['S']
BASE='results'
MODELS=['DenseNet121','InceptionResNetV2','InceptionV3','ResNet152V2']
SHORT=['Bladder','Breast','Lung','Prostate','Stomach']
# Fig 5: aggregated confusion matrices
fig,axs=plt.subplots(2,2,figsize=(10,10))
for ax,m in zip(axs.ravel(),MODELS):
    cm=np.array(R[f'{m}|WOA']['cm'])
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,square=True,xticklabels=SHORT,yticklabels=SHORT,annot_kws={'size':12},ax=ax)
    ax.set_title(m,fontsize=16); ax.set_xlabel('Predicted',fontsize=13); ax.set_ylabel('Actual',fontsize=13)
    ax.tick_params(axis='x',rotation=45,labelsize=10); ax.tick_params(axis='y',labelsize=10)
plt.tight_layout(); plt.savefig('results/fig_confusion_matrices.png',dpi=140); plt.close()
# Fig 4: mean +/- SD over 5 folds
cols={'DenseNet121':('#1f77b4','D','--'),'InceptionResNetV2':('#ff7f0e','o','--'),'InceptionV3':('#2ca02c','^','-'),'ResNet152V2':('#d62728','s','-')}
panels=[('loss','Train Loss','Loss'),('val_loss','Validation Loss','Loss'),('accuracy','Train Accuracy','Accuracy'),('val_accuracy','Validation Accuracy','Accuracy')]
fig,axs=plt.subplots(2,2,figsize=(14,9.4))
for m in MODELS:
    h=pd.read_excel(f'{BASE}/sonuclar_{m}_WOA_5fold/egitim_gecmisi_tum_foldlar.xlsx')
    c,mk,ls=cols[m]
    for ax,(col,t,yl) in zip(axs.ravel(),panels):
        g=h.groupby('epoch')[col]; mu=g.mean(); sd=g.std()
        ax.plot(mu.index,mu.values,ls,color=c,marker=mk,ms=4,mfc='none',lw=1.2,label=m)
        ax.fill_between(mu.index,mu-sd,mu+sd,color=c,alpha=0.12,lw=0)
        ax.set_title(t,fontsize=13); ax.set_xlabel('Epoch'); ax.set_ylabel(yl); ax.grid(True,ls='--',alpha=0.4)
for ax in axs[0]: ax.set_ylim(0,3.0)
h,l=axs[0,0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=4,frameon=True)
plt.tight_layout(rect=(0,0.04,1,1)); plt.savefig('results/fig_training_curves.png',dpi=110); plt.close()
print('ok')
