"""The last kill pushes the storm of the zone out of the picture: from the hit outwards violet and lightning go, the clean place from the 3D hill stands at the edges.
python k9.py part parts a b [redo] -> pc/f/<film frame>.png   |  python k9.py look out.jpg i i i"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
from zone import dz
from hill2 import RY
W,H=1920,1080; ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); K0=2431; OFF=1937; BEF=.45
x,y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32)); _u,_v=np.abs(x-959.5)/960,np.abs(y-539.5)/540
_r=np.maximum(np.hypot(_u,_v),np.maximum(_u,_v)*1.03); OUT=ss(.62,.86,_r)
box=lambda x0,x1,y0,y1,s:ss(x0-s,x0,x)*(1-ss(x1,x1+s,x))*ss(y0-s,y0,y)*(1-ss(y1,y1+s,y))
M=(OUT*(1-box(112,600,436,612,26))*(1-box(500,985,640,1100,60))).astype(np.float32)[...,None]; DI=np.hypot(x-960,(y-470)).astype(np.float32); _e=[]
def clean(i,L):
    if not _e:
        from endcam import End; from hill2 import P; h=np.load('projects/edit04/cl/hud9.npz'); _e.extend([End(),P,h['A'].astype(np.float32)[...,None],h['P'].astype(np.float32)])
    E,P,HA,HQ=_e; C,R,f=P.cam(min(max(i+OFF,4372),4462)); w,Zi=E.view(C,R,f,1.,0.); D=dz(L,1.).astype(np.float32); d=np.stack([(x-W/2)/f,(y-H/2)/(f*RY),np.ones_like(x)],-1)@R.astype(np.float32); q=d@E.RA.T.astype(np.float32); u=W/2+E.fA*q[...,0]/np.maximum(q[...,2],.05); xa=np.argmax(u>=5,1).astype(np.float32); xb=(W-1-np.argmax(u[:,::-1]<=W-6,1)).astype(np.float32); low=np.arange(H)>560; ok=Zi>0
    fl=np.argmax(ok,1).astype(np.float32); fr=(W-1-np.argmax(ok[:,::-1],1)).astype(np.float32); g=low&ok.any(1)&(fl<520); xa=np.where(g&(fl>1),np.maximum(xa,fl+4),xa); xb=np.where(g&(fr<W-2),np.minimum(xb,fr-4),xb); sm=lambda a,f:cv2.GaussianBlur(f(a[:,None],np.ones((41,1),np.uint8)),(1,0),0,sigmaY=10) if 0 else cv2.blur(f(a[:,None].astype(np.float32),np.ones((41,1),np.uint8)),(1,31))
    xa=sm(xa,cv2.dilate); xb=sm(xb,cv2.erode); xs=np.where(x<xa,np.minimum(2*xa-x,W-1),np.where(x>xb,np.maximum(2*xb-x,0),x)); w=cv2.remap(w,xs.astype(np.float32),y,cv2.INTER_LINEAR); bad=(cv2.remap(ok.astype(np.float32),xs.astype(np.float32),y,cv2.INTER_LINEAR)<.5)&(y>600); bad=cv2.dilate(bad.astype(np.uint8),np.ones((9,9),np.uint8)); m=M*(1-cv2.GaussianBlur(cv2.dilate(bad,np.ones((31,31),np.uint8)).astype(np.float32),(0,0),12))[...,None]; return D*(1-m)+(w*(1-HA)+HQ)*m
def pic(i):
    L=next(rd(i+OFF,i+OFF+1,1,W,H))[1].copy(); t=i-K0; Z=dz(L,BEF).astype(np.float32)
    if t<=0: return Z.clip(0,255).astype(np.uint8)
    rad=14*t+1.35*t*t; q=1-ss(rad-150,rad,DI)
    if rad<330: o=Z*(1-q[...,None])+dz(L,1.).astype(np.float32)*q[...,None]
    else: o=Z*(1-q[...,None])+clean(i,L)*q[...,None]
    if t<30:          # the front of the wave bends the picture a little
        a=9*np.exp(-((DI-rad+60)/48)**2)*(1-ss(22,30,t)); d=np.maximum(DI,1); o=cv2.remap(o,(x-a*(x-960)/d).astype(np.float32),(y-a*(y-470)/d).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return np.clip(o,0,255).astype(np.uint8)
if __name__=='__main__':
    if sys.argv[1]=='look':
        O=[]
        for i in map(int,sys.argv[3:]): a=cv2.resize(pic(i),(960,540),interpolation=cv2.INTER_AREA); cv2.putText(a,str(i),(8,530),0,.7,(0,0,255),2); O.append(a)
        while len(O)%2: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,90]); sys.exit()
    p,n,a,b=map(int,sys.argv[1:5])
    for i in range(a,b)[p::n]:
        q=f'projects/edit04/pc/f/{i:05d}.png'
        if os.path.exists(q) and 'redo' not in sys.argv: continue
        cv2.imwrite(q[:-4]+'.t.png',pic(i),[1,1]); os.replace(q[:-4]+'.t.png',q); print(i,end=' ',flush=True)
