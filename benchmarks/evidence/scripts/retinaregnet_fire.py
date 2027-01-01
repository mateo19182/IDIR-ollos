"""RetinaRegNet on FIRE with its authors' script and settings; only batching, model caching and plotting change.

retinaregnet_fire.py SEED [PAIR ...], from a folder that contains FIRE
"""
import sys,os,time,json,glob
S=os.environ['WORK']
os.environ['HF_HUB_OFFLINE']='1'
import matplotlib;matplotlib.use('Agg')
src=open(S+'/dl/rrn/Scripts/Python Scripts/retinaregnet_fire_evaluation_script.py').read()
src=src[:src.index('images,images_A,images_P,images_S,fixed_image_size,',src.index('def main('))]
exec(compile(src,'rrn','exec'))
SD=glob.glob(S+'/hf/models--sd2-community--stable-diffusion-2-1/snapshots/*')[0];_c=[];_F=SDFeaturizer;BS=int(os.environ.get('BS','2'))
class Cached:
    def __init__(s,sd_id=None):
        if not _c:_c.append(_F(SD))
        s.f=_c[0];s.f.pipe.to('cuda')
    def forward(s,x,t,u,prompt,ensemble_size=8): return torch.cat([_F.forward(s.f,x,t,u,prompt,BS) for _ in range(ensemble_size//BS)]).mean(0,keepdim=True)
    def __del__(s): s.f.pipe.to('cpu');torch.cuda.empty_cache()
SDFeaturizer=Cached
image_point_correspondences=lambda *a,**k:None
D=data_organization(os.path.join(os.getcwd(),'FIRE'),img_size)
imgs_,msz,fsz,fp,mp=D[0],D[12],D[4],D[16],None
names=[os.path.basename(i[0])[:3] for i in imgs_]
def one(i):
    im=imgs_[i];n=names[i];gt=np.loadtxt(f'FIRE/Ground Truth/control_points_{n}_1_2.txt');F_=[tuple(q) for q in gt[:,:2]];M_=[tuple(q) for q in gt[:,2:]]
    rp=lambda s:os.path.join(os.getcwd(),'FIRE_Image_Registration_Results',s,n[0]);sm=coordinates_rescaling(M_,2912,2912,img_size)
    kw=dict(up_ft_indices=2,timestep=1,N=1000,offset=0.01,window_size=51,max_dist=10,iccl=3,outlier_cond='affine',max_tries=2,num=100,clip=0.0,disp_clip=0.0,multi_ch=False,multi_iter=4,multi_img_size=230)
    o,c=main(im,rp('Stage1'),n,'1',img_size,thresh=25,**kw)
    ims,_,H=compute_homography_matrix_and_plot(im[::-1],img_size,o,c,rp('Stage1'),n,'1',disp_clip=0.0)
    if len(H)==0:return 10000.
    hi=coordinates_rescaling(transform_points_homography(sm,H),img_size,img_size,2912)
    o,c=main(ims,rp('Stage2'),n,'2',img_size,thresh=15,**kw)
    _,_,Pm=compute_third_order_polynomial_matrix_and_plot(ims[::-1],img_size,o,c,rp('Stage2'),n,'2',disp_clip=0.0)
    if len(Pm)==0:return 10000.
    return float(compute_landmark_error_fixed_space(transform_points_third_order_polynomial_matrix(o,c,img_size,2912),F_,hi,2912,(2912,2912)))
if __name__=='__main__':
    seed=int(sys.argv[1]);want=sys.argv[2:] or names;fn=f'rrn_{seed}.json';R=json.load(open(fn)) if os.path.exists(fn) else {}
    images=None
    for i,n in enumerate(names):
        if n not in want or n in R:continue
        t=time.time();images=imgs_[i];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);plt.close('all')
        R[n]=one(i);json.dump(R,open(fn,'w'));print('PAIR',n,round(R[n],2),f'{time.time()-t:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.1f}GB',flush=True)
