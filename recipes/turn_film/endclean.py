"""Last repairs of the closing place: whole tree out of a live frame, calm sky, no marks of the interface in plate B.  python endclean.py -> cl/hL.npz, cl/hB.npz (originals kept as *_raw.npz)"""
import sys,os,shutil,cv2,numpy as np,subprocess; sys.path[:0]=['projects/edit04','.']
from hill2 import P,RY
from studio.hdr import vf
W,H=1920,1080; K=2
for n in ('hL','hB'):
    if not os.path.exists(f'projects/edit04/cl/{n}_raw.npz'): shutil.copy(f'projects/edit04/cl/{n}.npz',f'projects/edit04/cl/{n}_raw.npz')
z=dict(np.load('projects/edit04/cl/hL_raw.npz'))
def live4k(k):
    q='projects/edit04/tmp/live4k_%d.png'%k
    if not os.path.exists(q): f=vf('projects/edit04/src.mp4'); subprocess.run(['ffmpeg','-v','error','-y','-ss','%.5f'%((k-.5)/60),'-i','projects/edit04/src.mp4','-frames:v','1','-vf',(f+',' if f else '')+'scale=3840:2160:flags=lanczos',q],check=True)
    return cv2.imread(q).astype(np.float32)
# the tree
k=4456; I=live4k(k); C,R,f=P.cam(k); CA,RA,fA=P.cam(4196); x0,y0=z['tree_at']; h,w=z['tree_inv'].shape
u,v=np.meshgrid(np.arange(w*K)/K+.25+x0,np.arange(h*K)/K+.25+y0); d=np.stack([(u-W/2)/fA,(v-H/2)/(fA*RY),np.ones_like(u)],-1)@RA; X=d*87.+CA; q=(X-C)@R.T; U=((W/2+f*q[...,0]/q[...,2])*K-.5).astype(np.float32); V=((H/2+f*RY*q[...,1]/q[...,2])*K-.5).astype(np.float32); t=cv2.remap(I,U,V,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
rb=t[...,2]-t[...,0]; sk=np.median(t[:20].reshape(-1,3),0); print('sky',sk,'rb sky %.0f tree %.0f'%(np.median(rb[:20]),np.median(rb[h:h+40,w-60:w+60]))); a=np.clip((cv2.GaussianBlur(rb,(0,0),.8)+28)/58,0,1); n,l,st,_=cv2.connectedComponentsWithStats((a>.3).astype(np.uint8)); big=1+int(np.argmax(st[1:,4])); a=a*cv2.dilate((l==big).astype(np.uint8),np.ones((5,5),np.uint8)); col=(t-(1-a[...,None])*sk)/np.maximum(a,.25)[...,None]; col=np.clip(col,0,255)
old=z['tree_im'].astype(np.float32); oa=z['tree_al'].astype(np.float32); rows=np.where(oa.max(1)>.5)[0]; top=rows[0]; ya=425; wy=np.clip((ya+30-np.arange(h*K))/60.,0,1)[:,None].astype(np.float32); mm=(a>.9)&(oa>.9); g=np.ones(3) if mm.sum()<500 else old[mm].mean(0)/col[mm].mean(0); print('gain',g.round(3)); z['tree_im']=np.clip(old*(1-wy[...,None])+col*g*wy[...,None],0,255).astype(np.uint8); z['tree_al']=(oa*(1-wy)+a*wy).astype(z['tree_al'].dtype)
# the sky: streaks of taken-out lightning go, clouds stay
s=z['sky'].astype(np.float32); 
for _ in range(3): s=cv2.bilateralFilter(s,25,16,11)
s=s+np.random.default_rng(3).normal(0,.7,s.shape).astype(np.float32); z['sky']=s.astype(z['sky'].dtype) if z['sky'].dtype!=np.uint8 else np.clip(s,0,255).astype(np.uint8)
np.savez('projects/edit04/cl/hL.npz',**z)
b=dict(np.load('projects/edit04/cl/hB_raw.npz')); no=np.zeros((H,W),np.uint8)
for x0,x1,y0,y1 in ((360,500,484,520),(374,398,530,600),(360,500,612,692),(1005,1080,464,506),(1780,1920,560,710),(820,1012,738,822),(1015,1285,850,1010)): no[y0:y1,x0:x1]=1          # marks of the interface that plate B still carries
b['no']=no; np.savez('projects/edit04/cl/hB.npz',**b)
c=z['tree_im'].astype(np.float32)*z['tree_al'][...,None]+np.float32([235,200,170])*(1-z['tree_al'][...,None]); cv2.imwrite('projects/edit04/tmp/tree.jpg',np.hstack([np.clip(t,0,255),c]).astype(np.uint8),[1,92])
