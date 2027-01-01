"""Round 1: same global map and loss, only the model of the residual changes.

residual_models.py run fire|coph dev|held STEP SHARD SHARDS MODEL:SIZE:SMOOTHNESS:LEARNING_RATE ...
"""
import sys,os,json,glob,itertools,collections,time,numpy as np,cv2,torch,torch.nn.functional as F
sys.path.insert(0,os.environ['ROUND1'])
import register_fire as rf
from register_fire import *
S=os.environ['WORK'];DEV=os.environ.get('DEV','cuda')
if DEV=='cuda': torch.cuda.set_per_process_memory_fraction(.13)
def fov(im):
    g=cv2.GaussianBlur(im.max(2),(0,0),2);n,l,st,_=cv2.connectedComponentsWithStats((g>25).astype('uint8'));k=1+st[1:,4].argmax()
    c,_=cv2.findContours((l==k).astype('uint8'),0,2);h=cv2.convexHull(max(c,key=cv2.contourArea));m=np.zeros(g.shape,'uint8');cv2.fillConvexPoly(m,h,1);return m
def loadc(f):
    j=json.load(open(f));im=cv2.imread(f'{S}/dl/ropimg/{os.path.basename(f)[:-5]}.jpg');m=fov(im);N=max(im.shape[:2]);p=lambda z:cv2.copyMakeBorder(z,0,N-z.shape[0],0,N-z.shape[1],cv2.BORDER_CONSTANT,value=0)
    im,m=p(im),p(m);m=cv2.erode(cv2.copyMakeBorder(m,1,1,1,1,cv2.BORDER_CONSTANT,value=0),np.ones((5,5)))[1:-1,1:-1]
    mt=torch.tensor(cv2.resize(m,(RES,RES),interpolation=0),device=DEV).float()[None,None];t=f'{S}/_{os.getpid()}.png';cv2.imwrite(t,im);x=load_image(t,mt);os.remove(t)
    return mt,x,{s['label']:s['points'][0] for s in j['shapes']}
def items(which,part,sub,sh,ns):
    if which=='coph':
        d=set(json.load(open(S+'/coph_dev.json')));q=collections.defaultdict(list)
        for f in glob.glob(S+'/dl/coph/*/*.json'): q[os.path.dirname(f)].append(f)
        pa=[(a,b) for k in sorted(q) for a,b in itertools.combinations(sorted(q[k],key=lambda f:int(f.split('_S')[-1].split('_')[0])),2) if (os.path.basename(a)[:3] in d)==(part=='dev')][::sub][sh::ns]
        for a,b in pa:
            A,B=loadc(a),loadc(b);ks=sorted(set(A[2])&set(B[2]));yield os.path.basename(a)[:-5]+'__'+os.path.basename(b)[:-5],A[1],B[1],A[0],B[0],np.array([[*A[2][k],*B[2][k]] for k in ks]),639
    else:
        D=S+'/data/FIRE/';mk=load_mask(D+'Masks/mask.png',DEV);dv=set(json.load(open(S+'/dev.json')))
        al=[os.path.basename(f).split('_')[2] for f in sorted(glob.glob(D+'Ground Truth/*'))]
        for n in [n for n in al if (n in dv)==(part=='dev')][::sub][sh::ns]: yield n,*[load_image(D+f'Images/{n}_{k}.jpg',mk) for k in(1,2)],mk,mk,np.loadtxt(glob.glob(D+f'Ground Truth/*{n}_1_2.txt')[0]),2911
class INR(torch.nn.Module):
    def __init__(s,w=256):
        super().__init__();s.n=MLP([2,w,w,w,2]);torch.nn.init.zeros_(s.n.layers[-1].weight);torch.nn.init.zeros_(s.n.layers[-1].bias)
    def forward(s,x):return s.n(x)
class Spline(torch.nn.Module):  # uniform cubic B-spline control grid
    def __init__(s,g):
        super().__init__();s.g=g;s.c=torch.nn.Parameter(torch.zeros((g+3)**2,2))
    def forward(s,x):
        p=(x.clamp(-1,1)+1)/2*s.g;i=p.detach().floor().clamp(0,s.g-1);t=p-i
        w=torch.stack([(1-t)**3,3*t**3-6*t**2+4,-3*t**3+3*t**2+3*t+1,t**3],-1)/6;k=i.long()[...,None]+torch.arange(4,device=x.device)
        return ((w[...,0,:,None]*w[...,1,None,:])[...,None]*s.c[k[...,0,:,None]+k[...,1,None,:]*(s.g+3)]).sum((-3,-2))
class Gauss(torch.nn.Module):  # movable nodes, normalised Gaussian blending over K neighbours, as in GPO
    def __init__(s,g,K=10):
        super().__init__();s.K=K;s.p=torch.nn.Parameter(grid_points(g,'cpu').reshape(-1,2).clone());s.d=torch.nn.Parameter(torch.zeros(g*g,2));s.r=torch.nn.Parameter(torch.full((g*g,),float(np.log(2/(g-1)))))
    def forward(s,x):
        with torch.no_grad(): k=torch.cdist(x,s.p).topk(min(s.K,len(s.p)),largest=False)[1]
        q=((x[:,None]-s.p[k])**2).sum(-1);w=torch.softmax(-q/(2*torch.exp(s.r[k])**2),-1);return (w[...,None]*s.d[k]).sum(1)
def make(m,size): return {'inr':INR,'spline':Spline,'gauss':Gauss}[m](size).to(DEV)
def residual(f0,m0,fm,mm,C,method,size,alpha,lr,its=300,seed=1):
    torch.manual_seed(seed);inside=fm[0,0].nonzero().flip(-1).float()/(RES-1)*2-1
    if method=='none': return (lambda x:basis(x)@C),0.
    net=make(method,size)
    for sigma,radius in rf.LOCAL_STAGES:
        with torch.no_grad():
            co=net(grid_points(129,DEV).reshape(-1,2)).view(129,129,2).permute(2,0,1)[None];warp=lambda x:basis(x)@C+sample(co,x)
            c,mt,w=patch_votes(masked_blur(f0,fm,sigma),masked_blur(m0,mm,sigma),fm,mm,warp,20,radius,12);k=w>0;c,tg,w=c[k],(mt-basis(c)@C)[k],w[k]/w[k].mean()
        opt=torch.optim.Adam(net.parameters(),lr=lr);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,its)
        for _ in range(its):
            x=inside[torch.randint(len(inside),(4000,),device=DEV)].requires_grad_(True);J=jacobian(x,net(x));det=torch.det(J+torch.eye(2,device=DEV))
            r2=((net(c)-tg)*(RES-1)/2).pow(2).sum(-1);L=(w*r2/(r2+4)).mean()+alpha*(.5*(J**2).sum((1,2))+(det-1)**2).mean();opt.zero_grad();L.backward();opt.step();sch.step()
    return (lambda x:basis(x)@C+net(x)),(det<=0).float().mean().item()
if __name__=='__main__':
    mode,which,part=sys.argv[1:4];sub,sh,ns=map(int,sys.argv[4:7]);cf=[(c.split(':')[0],int(c.split(':')[1]),float(c.split(':')[2]),float(c.split(':')[3])) for c in sys.argv[7:]];os.makedirs(S+'/gm',exist_ok=True);out=[]
    lim=int(os.environ.get('LIM','99999'))
    for n,f0,m0,fm,mm,l,N in itertools.islice(items(which,part,sub,sh,ns),lim):
        g=f'{S}/gm/{which}_{n}.pt'
        if os.path.exists(g): C=torch.load(g,weights_only=True).to(DEV)
        else:
            torch.manual_seed(1);C=global_map(f0,m0,fm,mm);torch.save(C.cpu(),g)
        p=torch.tensor(l,device=DEV).float()*2/N-1;row={}
        for c in cf:
            t=time.time();ph,fo=residual(f0,m0,fm,mm,C,*c)
            with torch.no_grad():e=((ph(p[:,:2])-p[:,2:])*N/2).norm(dim=1).tolist()
            row[':'.join(map(str,c))]=dict(e=e,fold=fo,t=time.time()-t)
        out.append((n,row));json.dump(out,open(f'{S}/cmp_{which}_{part}{sub}_{sys.argv[7].split(":")[0] if cf else "x"}_{os.environ.get("TAG","t")}_{sh}.json','w'))
        if lim<9: print(n,{k:round(float(np.mean(v['e'])),2) for k,v in row.items()},{k:round(v['t'],1) for k,v in row.items()},flush=True)
