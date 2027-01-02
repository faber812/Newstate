"""What is seen through the door and the right window pane while the wall still stands: straight from live frame 1002.  cl/wall3.npz -> cl/wall4.npz"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wallmos import clean
from wallfit import G,px
q=np.load('projects/edit04/cl/wall3.npz'); im=q['im'].copy(); op=q['op']; h,w=op.shape; raw=cv2.imread('projects/edit04/tmp/live4k_1002.png'); F=raw.copy()
def area(x0,x1,y0,y1): return slice(y0*2,y1*2),slice(x0*2,x1*2)
# the caption plate, the eye button, the weapon slot and the red zone's marks go; what was under the plates is still there, only darker
g=F.astype(np.float32); yy,xx=np.mgrid[0:2160,0:3840]; pl=np.clip((1205*2-xx)/10.,0,1)*np.clip((yy-658.5*2)/7.,0,1)*np.clip((743.5*2-yy)/7.,0,1); g=g/(1-.53*pl[...,None]); m=np.zeros((2160,3840),np.uint8)
t=raw[area(1030,1180,676,728)].astype(int); m[area(1030,1180,676,728)]=cv2.dilate((t[...,1:].min(-1)>96).astype(np.uint8),np.ones((9,9),np.uint8)); m[area(1030,1210,653,664)]=1; m[area(1030,1210,738,749)]=1; m[area(1198,1210,653,749)]=1
t=raw[area(1030,1180,824,922)].astype(int); m[area(1030,1180,824,922)]|=cv2.dilate(((t[...,1]-t[...,0]>26)|(t.min(-1)>120)).astype(np.uint8),np.ones((9,9),np.uint8))
z=np.load('projects/edit04/cl/tc_plain.npz'); T=cv2.resize(np.clip(z['T'].astype(np.float32),.3,1),(3840,2160)); C=cv2.resize(np.clip(z['C'].astype(np.float32),0,255),(3840,2160)); q_=area(1040,1136,446,566); yc,xc=np.mgrid[446:566:.5,1040:1136:.5]; r=np.hypot((xc-1088)/37.,(yc-506)/46.); e=(raw[q_].astype(np.float32)-C[q_])/T[q_][...,None]; g[q_]=np.where((r<1.06)[...,None],e,g[q_]); m[q_]|=((np.abs(r-1)<.1)|(C[q_].max(-1)>26)).astype(np.uint8)
m[area(1020,1060,532,548)]=1; m[area(1180,1300,484,548)]|=cv2.dilate((raw[area(1180,1300,484,548)].min(-1)>215).astype(np.uint8),np.ones((5,5),np.uint8))
g=np.clip(g,0,255).astype(np.uint8); b=(slice(880,2100),slice(2040,2680)); g[b]=cv2.inpaint(g[b],m[b],7,cv2.INPAINT_TELEA); F=g.astype(np.float32)
for x0,x1,y0,y1 in ((3143,3527,308,982),):
    xx,yy=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1)); p=px(G.w((xx.ravel()+.5)/320.-11.,G.ZT-(yy.ravel()+.5)/320.),G.cam); u=(p[:,0]*2-.5).reshape(xx.shape).astype(np.float32); v=(p[:,1]*2-.5).reshape(xx.shape).astype(np.float32); s=cv2.remap(F,u,v,cv2.INTER_LINEAR); ok=(u>12).astype(np.float32); ed=np.minimum(np.minimum(xx-x0,x1-1-xx),np.minimum(yy-y0,y1-1-yy)); a=(np.clip(ed/4.,0,1)*cv2.GaussianBlur(ok,(0,0),3))[...,None]; a=a*(op[y0:y1,x0:x1]>0)[...,None]; im[y0:y1,x0:x1]=(im[y0:y1,x0:x1]*(1-a)+s*a).clip(0,255).astype(np.uint8); cv2.imwrite(f'projects/edit04/tmp/door{x0}.jpg',im[y0-60:y1+60,x0-60:x1+60])
np.savez('projects/edit04/cl/wall4.npz',im=im,op=op)
