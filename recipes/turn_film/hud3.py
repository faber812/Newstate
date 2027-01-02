"""The interface of live frame 1002 as layers: cover and premultiplied colour.  -> cl/hud3.npz (A,P all; Aw,Pw warning; Ac,Pc caption; Ak,Pk kill line; An,Pn compass numbers), tmp/hud3.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from walls import Scene,ss,W,H
from sheet import rd
S=Scene(); w,_=S.view(824,4); x=next(rd(1002,1003,1,W,H))[1].astype(np.float32); z=np.load('projects/edit04/cl/tc_plain.npz'); zT=np.clip(z['T'].astype(np.float32),0,1); zC=np.clip(z['C'].astype(np.float32),0,255)
g=cv2.GaussianBlur(x,(0,0),25)/np.maximum(cv2.GaussianBlur(w,(0,0),25),8); print('live against 3D, typical gain',np.round(np.median(x.reshape(-1,3)/np.maximum(w.reshape(-1,3),8),0),3))
def box(b,wd=None):
    x0,x1,y0,y1,k=b; q=slice(y0,y1),slice(x0,x1); xx,ww=x[q],(w if wd is None else wd)[q]; lx,lw=xx.mean(-1),ww.mean(-1); yy,xg=np.mgrid[0:y1-y0,0:x1-x0]; ed=np.minimum(np.minimum(xg,x1-x0-1-xg),np.minimum(yy,y1-y0-1-yy)).astype(np.float32); pl=np.zeros_like(lx)
    if k==3: a=np.clip((ed-3)/2.5,0,1)
    elif k==6: d=np.abs(xx-ww).max(-1); a=ss(55,120,d).astype(np.float32)*np.clip(ed/8,0,1); return q,a,xx*a[...,None]+np.maximum(xx-ww,0)*((1-a)*np.clip(ed/14,0,1))[...,None]
    else:
        if k==1: i=(lx<lw*.95)&(ed>6); t=float(np.clip(np.median((lx/np.maximum(lw,12))[i]),.2,1)) if i.any() else 1.; dk=cv2.GaussianBlur((lx<lw*(t+.2)).astype(np.float32),(0,0),2.); rows=(dk.mean(1)>.22).astype(np.float32); cols=(dk.mean(0)>.12).astype(np.float32); pl=cv2.GaussianBlur(rows[:,None]*cols[None],(0,0),1.2)*(1-t); print(b,'plate %.2f'%t)
        d=xx-ww*(1-pl[...,None]); br=d.max(-1); a=ss(34,78,br).astype(np.float32)*np.clip(ed/3,0,1)
        if k==4: th=(xx-cv2.morphologyEx(xx,cv2.MORPH_OPEN,np.ones((13,13),np.uint8))).max(-1); a=a*ss(26,60,th)
        if k==5: a=ss(30,70,(xx.max(-1)-xx.min(-1))-(ww.max(-1)-ww.min(-1))*(1-pl)).astype(np.float32)*ss(10,40,br)*np.clip(ed/3,0,1)
    cov=1-(1-a)*(1-pl); return q,cov.astype(np.float32),xx*a[...,None]
def layer(B):
    A=np.zeros((H,W),np.float32); Q=np.zeros((H,W,3),np.float32)
    for b in B: q,a,p=box(b); m=a>A[q]; A[q]=np.where(m,a,A[q]); Q[q]=np.where(m[...,None] if b[4]!=6 else True,p,Q[q])
    return A,Q
A,Q=layer([(1650,1800,962,1064,4),(724,890,820,1062,3),(926,958,532,548,0),(962,994,532,548,0),(862,890,532,548,0),(1030,1056,532,548,0),(953,967,420,455,0),(953,967,625,660,0),(938,984,514,566,4)])
# still parts of the interface come from the long record of it
for x0,x1,y0,y1 in ((1836,1898,104,406),(1668,1726,2,54),(1206,1280,68,140),(1586,1678,396,524),(1698,1780,536,630),(156,256,642,766),(460,540,934,1030),(516,620,792,916),(1400,1496,922,1036),(1300,1402,916,1040),(1168,1236,918,1012),(918,1178,824,922),(128,396,1000,1072),(614,690,988,1062),(680,1230,1022,1062),(1044,1132,452,562),(128,460,6,60),(624,1300,8,44)):
    q=slice(y0,y1),slice(x0,x1); yy,xg=np.mgrid[0:y1-y0,0:x1-x0]; ed=np.clip(np.minimum(np.minimum(xg,x1-x0-1-xg),np.minimum(yy,y1-y0-1-yy))/4.,0,1); al=(1-zT[q]); al=np.where(al<.05,0,al)*ed; c=np.where((al>0)[...,None],zC[q],np.where(zC[q].max(-1)[...,None]>40,zC[q],0))*ed[...,None]; A[q]=np.maximum(A[q]*0,al); Q[q]=c
for b in ((138,172,10,58,1),(244,272,10,58,1),(348,372,10,58,1),(1600,1666,486,520,4),(396,690,1034,1070,4)): q,a_,p_=box(b); A[q]=np.maximum(a_,(1-zT[q]) if b[4]==4 and b[2]<600 else 0); Q[q]=np.where((a_>.02)[...,None],p_,0)
An,Pn=layer([(626,1300,44,80,4)]); Ao,Po=layer([(1030,1104,0,36,1)]); m=Ao>A; A=np.maximum(A,Ao); Q=np.where(m[...,None],Po,Q)
Aw,Pw=layer([(880,1040,60,186,6),(744,1176,176,256,1)]); 
A_c=np.zeros((H,W),np.float32); P_c=np.zeros((H,W,3),np.float32); yy,xg=np.mgrid[0:H,0:W]; pl=.54*ss(712,726,xg)*(1-ss(1196,1210,xg))*ss(658,664,yy)*(1-ss(738,744,yy)); tx=ss(120,185,np.minimum(x[...,1],x[...,2]))*((yy>680)&(yy<724)&(xg>752)&(xg<1168)); tx=np.where((xg<880)&(yy<684),0,tx); Ac=(1-(1-pl)*(1-tx)).astype(np.float32); Pc=(x*tx[...,None]).astype(np.float32); Ak,Pk=layer([(138,570,446,504,1)])
np.savez('projects/edit04/cl/hud3.npz',**{k:v.astype(np.float16) for k,v in dict(A=A,P=Q,An=An,Pn=Pn,Aw=Aw,Pw=Pw,Ac=Ac,Pc=Pc,Ak=Ak,Pk=Pk).items()})
O=[]
for bg in (np.full((H,W,3),170.,np.float32),w):
    o=bg.copy()
    for a,p in ((A,Q),(An,Pn),(Aw,Pw),(Ak,Pk),(Ac,Pc)): o=o*(1-a[...,None])+p
    O.append(np.clip(o,0,255).astype(np.uint8))
cv2.imwrite('projects/edit04/tmp/hud3.jpg',cv2.resize(np.vstack(O),None,fx=.8,fy=.8,interpolation=cv2.INTER_AREA),[1,90])
