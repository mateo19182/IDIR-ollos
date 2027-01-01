"""Round 1 settings on FIMD and FLoRI21, before either had been used.

round1_fimd_flori21.py fimd|flori SHARD SHARDS 0
"""
import sys
sys.argv,ar=sys.argv[:1],sys.argv[1:]
from residual_models import *
which,sh,ns,wide=ar[0],int(ar[1]),int(ar[2]),int(ar[3]);out={}
if wide: rf.SCALES=rf.SCALES+[1.35,1.45,1.55]   # same ~7% steps, larger zoom only
_pv=rf.patch_votes
def safe(f,m,fm,mm,warp,*a):   # a candidate with no overlapping patch gets no votes instead of a crash
    try: return _pv(f,m,fm,mm,warp,*a)
    except RuntimeError as e:
        if 'CUFFT_INVALID_SIZE' not in str(e): raise
        z=torch.zeros(0,2,device=DEV);return z,z,z[:,0]
rf.patch_votes=safe
def ld(f):
    im=cv2.imread(f);N=max(im.shape[:2])
    if which=='fimd': m=fov(im)
    else: m=np.zeros(im.shape[:2],'uint8');m[3:-3,3:-3]=1
    p=lambda z:cv2.copyMakeBorder(z,0,N-z.shape[0],0,N-z.shape[1],cv2.BORDER_CONSTANT,value=0)
    im,m=p(im),p(m)
    if which=='fimd': m=cv2.erode(cv2.copyMakeBorder(m,1,1,1,1,cv2.BORDER_CONSTANT,value=0),np.ones((25,25)))[1:-1,1:-1]
    mt=torch.tensor(cv2.resize(m,(RES,RES),interpolation=0),device=DEV).float()[None,None];t=f'{S}/_{os.getpid()}.png';cv2.imwrite(t,im);x=load_image(t,mt);os.remove(t);return x,mt,N
B=S+'/dl/bench/'
if which=='fimd': P=[(n,f'{B}fimd/x/FIMD/{n}_r_t/{n}_r.jpg',f'{B}fimd/x/FIMD/{n}_r_t/{n}_t.jpg',np.loadtxt(f'{B}fimd/x/FIMD/{n}_r_t/control_points_{n}_r_t.txt')) for n in [f'{i:02d}' for i in range(1,71)]]
else:
    P=[]
    for s in range(1,6):
        D=f'{B}flori21/FLoRI21_DataPort/data/Subject_{s}/'
        for i in range(1,len(glob.glob(D+'FA/*'))+1): P.append((f'S{s}_{i}',D+f'Montage/Montage_Subject_{s}.tif',D+f'FA/Raw_FA_{i}_Subject_{s}.tif',np.loadtxt(D+f'ControlPoints/ControlPoints_Montage_FA_{i}_Subject_{s}.txt',delimiter=',')))
for n,a,b,l in P[sh::ns]:
    t=time.time();f0,fm,Na=ld(a);m0,mm,Nb=ld(b);l=torch.tensor(l,device=DEV).float();pf=l[:,:2]*2/(Na-1)-1;torch.manual_seed(1);C=global_map(f0,m0,fm,mm);row={'before':((l[:,:2]*Nb/Na-l[:,2:]).norm(dim=1)).tolist(),'N':Nb,'mask':[fm.mean().item(),mm.mean().item()]}
    for k,c in dict(none=('none',0,0,0),inr=('inr',256,5,2e-4),spline=('spline',32,.5,2e-3)).items():
        ph,fo=residual(f0,m0,fm,mm,C,*c)
        with torch.no_grad(): row[k]=(((ph(pf)+1)*(Nb-1)/2)-l[:,2:]).norm(dim=1).tolist()
        row['fold_'+k]=fo
    out[n]=row;print(n,*[f"{k} {np.mean(row[k]):.1f}" for k in('before','none','inr','spline')],'mask %.2f %.2f'%tuple(row['mask']),f'{time.time()-t:.0f}s',flush=True)
    json.dump(out,open(f'{S}/new_{which}_w{wide}_{sh}.json','w'))
