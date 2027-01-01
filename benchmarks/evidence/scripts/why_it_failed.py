"""Draws figures/why_it_failed.png. Needs FIRE in data/FIRE."""
import glob,os,numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','..');D=ROOT+'/data/FIRE/';S=512;K=2912/S;TT=np.linspace(-.5,1.5,81)
mk=cv2.resize(cv2.erode((cv2.imread(D+'Masks/mask.png',0)>0).astype('uint8'),np.ones((25,25))),(S,S),interpolation=0)
bl=lambda z,s:cv2.GaussianBlur(z,(0,0),s)
def ncc(a,b,w): a=a[w]-a[w].mean();b=b[w]-b[w].mean();return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-9))
def norm(x): m=mk.astype('float32');mu=bl(x*m,20)/(bl(m,20)+1e-4);y=(x-mu)*m;return y/(np.sqrt(bl(y*y,20)/(bl(m,20)+1e-4))+1)
def one(f):
    n=os.path.basename(f).split('_')[2];I=[cv2.resize(cv2.imread(D+f'Images/{n}_{k}.jpg'),(S,S),interpolation=3) for k in(1,2)];l=np.loadtxt(f)/K
    A=np.linalg.lstsq(np.c_[l[:,:2],np.ones(len(l))],l[:,2:],rcond=None)[0].T;Id=np.array([[1.,0,0],[0,1,0]])
    g=[np.dot(i[...,::-1].astype('float32'),[.2989,.587,.114]).astype('float32') for i in I];q=[norm(i[...,1].astype('float32')) for i in I];r=[]
    for t in TT:
        M=(1-t)*Id+t*A;w=lambda z,i=1:cv2.warpAffine(z,M,(S,S),flags=i|cv2.WARP_INVERSE_MAP);ov=(w(mk,0)>0)&(mk>0)
        r.append((ncc(g[0],w(g[1]),mk>0),ncc(q[0],w(q[1]),ov) if ov.sum()>500 else np.nan))
    return n,np.array(r)
if __name__=='__main__':
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(2) as p: R=dict(p.map(one,sorted(glob.glob(D+'Ground Truth/*'))))
    i0,i1=np.abs(TT).argmin(),np.abs(TT-1).argmin()
    for c in('S','P','A','SPA'):
        k=[n for n in R if n[0] in c];print(c,len(k),'raw worse at truth than unmoved',sum(R[n][i1,0]<R[n][i0,0] for n in k),'normalised',sum(R[n][i1,1]<R[n][i0,1] for n in k))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    k=[n for n in R if n[0]=='S'];fig,ax=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
    for a,j,t in zip(ax,(0,1),('Thesis: grey image','Now: local contrast normalised')):
        Y=np.array([R[n][:,j] for n in k]);lo,md,hi=np.nanpercentile(Y,[25,50,75],0);a.fill_between(TT,lo,hi,color='#1a7f5a' if j else '#c8553d',alpha=.2,lw=0);a.plot(TT,md,color='#1a7f5a' if j else '#c8553d',lw=2)
        a.axvline(0,color='#999',lw=1,ls=':');a.axvline(1,color='#333',lw=1,ls='--');a.set_title(t,fontsize=11);a.set_xticks([0,1]);a.set_xticklabels(['not moved','correct\nalignment']);a.spines[['top','right']].set_visible(False)
    ax[0].set_ylim(0,1);ax[0].set_ylabel('similarity (NCC), 71 FIRE S pairs');plt.tight_layout();plt.savefig(ROOT+'/figures/why_it_failed.png',dpi=130)
