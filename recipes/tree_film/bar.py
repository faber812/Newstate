"""Flat things the game lays over the picture, taken off again: the flashing block of the last kill, the dark line of another player on kill 7"""
import os,cv2,numpy as np
T='projects/ny27/tmp/'; W,H=1920,1080
def smooth(x,a,b): t=np.clip((np.asarray(x,np.float32)-a)/(b-a),0,1); return t*t*(3-2*t)
_b={}
def unblock(f,q,raw=False):
    """takes the flashing block off a picture at source position q; raw = the recording itself, else the picture without buttons (its panels are brighter)"""
    if not _b:
        z=np.load(T+'block10.npz'); _b.update({k:z[k] for k in z.files}); m=np.zeros((H,W),np.float32); m[829:890,918:1168]=1; m[821:890,735:882]=1; _b['pan']=cv2.GaussianBlur(m,(0,0),1.)[...,None]
    i=np.clip(q-_b['q'][0],0,len(_b['q'])-1); a=int(i); u=i-a; e=min(a+1,len(_b['q'])-1); A=(_b['add'][a]*(1-u)+_b['add'][e]*u)[None]; Y=_b['Y'][:,None,None]; w=(1-float(smooth(q,4042.5,4047)))*(1-smooth(cv2.GaussianBlur(f.max(-1),(0,0),2.),95,190))[...,None]
    if not raw: A=A*(1-_b['pan'])+(_b['low'][a]*(1-u)+_b['low'][e]*u)[None]*_b['pan']
    A=A*(1-smooth(f.min(-1),185,235))[...,None]; return ((f-A*Y)/(1-_b['al'][None,:,None]*Y*w)).clip(0,255)
_w={}
def wall7(f,q):
    """kill 7: the other player's strip hides the wall. Its darkness is divided out, its letters are filled from the wall beside them"""
    if not _w: z=np.load(T+'bar7.npz'); _w['t']=z['t']
    y0,y1,x0,x1=640,768,545,1385; c=f[y0:y1,x0:x1]; g=c/_w['t'][...,None]; m=g.max(-1); e=cv2.erode(cv2.GaussianBlur(m,(0,0),1.),np.ones((15,15))); b=cv2.GaussianBlur(e,(0,0),8); k=(smooth(m-b,38,62)*smooth(c.max(-1),84,112)*(_w['t']<.9)); k=cv2.dilate((k>.3).astype(np.uint8),np.ones((7,7))); g=g.clip(0,255).astype(np.uint8); g=cv2.inpaint(np.ascontiguousarray(g),k,4,cv2.INPAINT_TELEA).astype(np.float32); o=f.copy(); w=(1-smooth(_w['t'],.93,.99))[...,None]; w=np.maximum(w,cv2.GaussianBlur(k.astype(np.float32),(0,0),1.)[...,None]); o[y0:y1,x0:x1]=c*(1-w)+g*w; return o
def measure7():
    rd=lambda q:cv2.imread(f'{T}clean/{q:05d}.png')[...,::-1].astype(np.float32); y0,y1,x0,x1=640,768,545,1385; R=[]
    for q in range(2470,2520,3):
        f=rd(q); c=f[y0:y1,x0:x1].mean(-1); u=cv2.GaussianBlur(f[640:656].mean((0,2))[None],(0,0),9)[0][x0:x1]; d=cv2.GaussianBlur(f[754:768].mean((0,2))[None],(0,0),9)[0][x0:x1]; t=np.linspace(0,1,y1-y0)[:,None]; R.append(c/(u*(1-t)+d*t+1))
    M=np.median(np.stack(R),0); s=np.r_[14:64,700:760]; r=np.median(M[:,s],1); r=np.where((np.arange(y0,y1)>=662)&(np.arange(y0,y1)<=746),np.minimum(r,1),1); print('rows',[(y0+i,round(float(r[i]),2)) for i in range(14,112,6)]); lo=float(np.median(r[34:86])); X=np.median(M[34:86],0); print('columns',[(x0+i,round(float(X[i]),2)) for i in list(range(0,44,4))+list(range(796,840,4))],'inside',round(lo,2))
    a=((1-r)/(1-lo)).clip(0,1.1); xs=np.arange(x0,x1); left=float(np.interp(.5,((1-cv2.GaussianBlur(X[None,:40].astype(np.float32),(0,0),1.5)[0])/(1-lo)).clip(0,1),np.arange(40))) if 0 else 562-x0; h=smooth(xs,560,570)*(1-smooth(xs,1358,1368)); t=1-(1-lo)*a[:,None]*h[None]; np.savez(T+'bar7.npz',t=t.astype(np.float32)); print('saved',t.min(),t.max())
if __name__=='__main__': measure7()
