"""Round 1 settings on MEMO, before it had been used.

round1_memo.py SHARD SHARDS
"""
import sys
sys.argv,ar=sys.argv[:1],sys.argv[1:]
from residual_models import *
import csv
M=S+'/dl/bench/memo/';sh,ns=int(ar[0]),int(ar[1]);out={}
def ld(f,N):
    im=cv2.imread(f);m=np.zeros((N,N),'uint8');m[3:im.shape[0]-3,3:im.shape[1]-3]=1;p=np.zeros((N,N,3),'uint8');p[:im.shape[0],:im.shape[1]]=im
    mt=torch.tensor(cv2.resize(m,(RES,RES),interpolation=0),device=DEV).float()[None,None];t=f'{S}/_{os.getpid()}.png';cv2.imwrite(t,p);x=load_image(t,mt);os.remove(t);return x,mt
for r in list(csv.DictReader(open(M+'gt.csv',encoding='utf-8-sig')))[sh::ns]:
    a,b=M+f"svp/{r['Pair_OCTA']}.png",M+f"ema/{r['Pair_EMA']}.png";sz=[cv2.imread(f).shape[:2] for f in(a,b)];N=max(max(s) for s in sz)
    f0,fm=ld(a,N);m0,mm=ld(b,N);l=np.array([[float(r[f'{k}_{c}{i}']) for k in('OCTA','EMA') for c in 'xy'] for i in range(1,7)]);p=torch.tensor(l,device=DEV).float()*2/(N-1)-1;row={'size':sz,'before':np.sqrt(((l[:,:2]-l[:,2:])**2).sum(1).mean())}
    torch.manual_seed(1);C=global_map(f0,m0,fm,mm)
    for k,c in dict(none=('none',0,0,0),inr=('inr',256,5,2e-4),spline=('spline',32,.5,2e-3)).items():
        ph,_=residual(f0,m0,fm,mm,C,*c)
        with torch.no_grad(): row[k]=((ph(p[:,:2])-p[:,2:])*(N-1)/2).norm(dim=1).tolist()
    out[r['Pair_EMA']]=row;json.dump(out,open(f'{S}/memo_{sh}.json','w'))
