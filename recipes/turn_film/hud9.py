"""The interface of live frame 4456 as a layer: cover and premultiplied colour.  -> cl/hud9.npz (A,P), tmp/hud9.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from endcam import End; from hill2 import P as PL; from zone import dz
from sheet import rd
W,H=1920,1080; ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
E=End(); C,R,f=PL.cam(4456); w,_=E.view(C,R,f,1.,0.); x=dz(next(rd(4456,4457,1,W,H))[1].copy(),1.).astype(np.float32)
z=np.load('projects/edit04/cl/tc_zone.npz'); T=z['T'].astype(np.float32).copy(); T[T>.985]=1; near=np.zeros((H,W),np.uint8)
# known places of the interface: x0,x1,y0,y1 and whether a dark plate lies under it
BOX=[(128,460,8,58,1),(624,1302,0,78,1),(1146,1282,88,128,1),(1262,1352,0,34,4),(1670,1724,4,54,4),(1838,1894,112,402,1),(130,566,448,500,1),(130,566,528,584,1),(360,470,460,680,5),(164,250,650,760,2),(1392,1460,410,490,2),(1588,1674,398,520,2),(1704,1774,546,620,2),(1836,1906,640,676,4),(720,1204,662,740,1),(516,612,796,904,2),(460,540,934,1030,2),(620,682,922,1062,3),(724,890,820,1062,3),(920,1176,826,920,1),(1172,1238,920,1006,1),(1232,1296,916,1066,3),(1300,1400,908,1040,2),(1404,1492,926,1036,2),(1654,1792,964,1062,4),(128,620,1000,1070,4),(886,962,440,620,0),(956,964,410,660,0),(880,1040,530,548,0)]
A=np.zeros((H,W),np.float32); Q=np.zeros((H,W,3),np.float32)
for x0,x1,y0,y1,k in BOX:
    q=slice(y0,y1),slice(x0,x1); xx,ww=x[q],w[q]; lx,lw=xx.mean(-1),ww.mean(-1); m=np.ones((y1-y0,x1-x0),np.float32); yy,xg=np.mgrid[0:y1-y0,0:x1-x0]; ed=np.minimum(np.minimum(xg,x1-x0-1-xg),np.minimum(yy,y1-y0-1-yy)).astype(np.float32)
    if k==3: a=np.clip((ed-3)/2.5,0,1); pl=np.zeros_like(a)
    else:
        if k==1: r=np.median((lx/np.maximum(lw,20))[(lx<lw*.95)&(ed>6)]) if ((lx<lw*.95)&(ed>6)).any() else 1; t=float(np.clip(r,.25,1)); dk=cv2.GaussianBlur((lx<lw*(t+.14)).astype(np.float32),(0,0),2.); rows=(dk.mean(1)>.25).astype(np.float32); cols=(dk.mean(0)>.12).astype(np.float32); pl=cv2.GaussianBlur(rows[:,None]*cols[None],(0,0),1.2)*(1-t)
        elif k==2: cy,cx=(y1-y0-1)/2,(x1-x0-1)/2; rr=np.hypot((yy-cy),(xg-cx)); rad=min(cy,cx)-4; disc=np.clip((rad-rr)/2.5,0,1); i=(rr<rad*.85)&(lx<lw*.97); t=float(np.clip(np.median((lx/np.maximum(lw,20))[i]) if i.any() else 1,.3,1)); pl=disc*(1-t)
        else: pl=np.zeros_like(lx)
        base=ww*(1-pl[...,None]); d=xx-base; br=d.max(-1); sat=xx.max(-1)-xx.min(-1); a=ss(34,78,br)*np.clip(ed/3,0,1)
        if k==0: a=np.maximum(ss(38,80,np.abs(d).max(-1)),0)*np.clip(ed/3,0,1)
    cov=1-(1-a)*(1-pl); old=A[q].copy(); A[q]=np.maximum(old,cov); Q[q]=np.where((cov>old)[...,None],xx*a[...,None],Q[q])
zT=np.clip(z['T'].astype(np.float32),0,1); zC=np.clip(z['C'].astype(np.float32),0,255)
# the bottom line: the long record of it is cleaner than one frame
A[996:1072,120:396]=0; Q[996:1072,120:396]=0
for x0,x1,y0,y1,k in ((128,214,1004,1028,0),(128,226,1028,1070,1),(226,396,1034,1070,0),(462,540,936,1032,1),(616,674,922,1050,1)):
    q=slice(y0,y1),slice(x0,x1); c=zC[q]; a=(1-zT[q]) if k else np.clip(c.max(-1)/225,0,1)*ss(30,70,c.max(-1)); a=np.where(a<.06,0,a); A[q]=a; Q[q]=np.minimum(c,a[...,None]*255) if k else c*ss(30,70,c.max(-1))[...,None]
np.savez('projects/edit04/cl/hud9.npz',A=A.astype(np.float16),P=Q.astype(np.float16)); g=np.full((H,W,3),150.,np.float32); cv2.imwrite('projects/edit04/tmp/hud9.jpg',np.clip(g*(1-A[...,None])+Q,0,255).astype(np.uint8),[1,92])
