"""Player masks made steady over time; the white parts (hat, rifle) and the red glove come from their colours.  -> cl/him4/<k>.png (uint8 cover), tmp/him4.jpg"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
W,H=1920,1080; X0,X1,Y0,Y1=560,1100,420,1080; ks=list(range(1001,1138)); q=(slice(Y0,Y1),slice(X0,X1))
M={k:(cv2.imread(f'projects/edit04/cl/him3/{k:05d}.png',0)[q]>127).astype(np.uint8) for k in ks}; F={k:f[q].copy() for k,f in rd(ks[0],ks[-1]+1,1,W,H)}
yy,xx=np.mgrid[Y0:Y1,X0:X1]; plate=((yy>=657)&(yy<=744)&(xx>=718)&(xx<=1204))
def hat(f):
    f=f.astype(int); r=(f[...,2]>120)&(f[...,1]<70)&(f[...,0]<75)&(yy>540)&(yy<700)&(xx>700)&(xx<1000); y,x=np.where(r); return np.array([np.median(x)+X0,np.median(y)+Y0])
P={k:hat(F[k]) for k in ks}; ps=np.array([P[k] for k in ks]); ps=np.stack([np.convolve(np.pad(ps[:,c],2,'edge'),np.ones(5)/5,'valid') for c in (0,1)],1); print('hat x %.0f..%.0f y %.0f..%.0f'%(ps[:,0].min(),ps[:,0].max(),ps[:,1].min(),ps[:,1].max()))
cl=lambda m,n:cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))); op=lambda m,n:cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)))
B={}; U={}
for i,k in enumerate(ks):
    f=F[k].astype(np.float32); hx,hy=ps[i]; g=f.mean(-1); cf=float(np.clip(np.median(g[666-Y0:676-Y0,1030-X0:1098-X0])/max(np.median(g[750-Y0:762-Y0,1030-X0:1098-X0]),1),.47,1.)) if k<1086 else 1.; cf=.47 if k<1070 else cf; cap=np.where(plate,cf,1.)[...,None]; w=f/cap; lo=w.min(-1); R,G,Bl=w[...,2],w[...,1],w[...,0]; m=M[k].copy()
    low=(xx>900)&(yy>790); d=cv2.GaussianBlur(f.max(-1),(0,0),1.5)<88; d=cl((d&(m>0)&low).astype(np.uint8),11); m=np.where(low,d,m).astype(np.uint8)
    white=lo>215; red=(R>125)&(G<.45*R)&(Bl<.5*R); dx,dy=xx-hx,yy-hy
    pom=white&(dx>-105)&(dx<78)&(dy>-25)&(dy<112); gun=(white|red|((lo>168)&((w.max(-1)-lo)<26)))&(dx>28)&(dx<128)&(dy>-125)&(dy<290); hr=red&(np.abs(dx)<80)&(np.abs(dy)<70)
    edge=((np.abs(yy-659)<7)|(np.abs(yy-744)<7))&(k<1086); vk=np.ones((17,1),np.uint8); cv_=lambda z:cv2.morphologyEx((z&~edge).astype(np.uint8),cv2.MORPH_CLOSE,vk); u=op(cl(cv_(pom|hr),5),5)|op(cl(cv_(gun),7),5); n,lab,st,_=cv2.connectedComponentsWithStats(u); t=cv2.dilate(m,np.ones((9,9),np.uint8))
    for j in range(1,n):
        if st[j,4]<160 or not (t[lab==j]>0).any(): u[lab==j]=0
    B[k]=m; U[k]=u
os.makedirs('projects/edit04/cl/him4',exist_ok=True); A={}; h,w=Y1-Y0,X1-X0
def med(D,i,r):
    S=[cv2.warpAffine(D[ks[j]].astype(np.float32),np.float32([[1,0,ps[i,0]-ps[j,0]],[0,1,ps[i,1]-ps[j,1]]]),(w,h)) for j in range(max(0,i-r),min(len(ks),i+r+1))]; return (np.median(np.stack(S),0)>.5).astype(np.uint8)
for i,k in enumerate(ks):
    m=med(B,i,3)|med(U,i,1); m=cl(m,7); n,lab,st,_=cv2.connectedComponentsWithStats(m); big=1+np.argmax(st[1:,4])
    for j in range(1,n):
        if j!=big and (st[j,4]<1200 or st[j,0]+st[j,2]/2>985-X0): m[lab==j]=0
    n,lab,st,_=cv2.connectedComponentsWithStats(1-m)
    for j in range(1,n):
        if st[j,4]<500: m[lab==j]=1
    a=cv2.GaussianBlur(cv2.erode(m,np.ones((2,2),np.uint8)).astype(np.float32),(0,0),.9); A[k]=a; o=np.zeros((H,W),np.uint8); o[q]=(a*255).astype(np.uint8); cv2.imwrite(f'projects/edit04/cl/him4/{k:05d}.png',o)
d=[float(np.abs(A[k]-A[k-1]).mean()*1000) for k in ks[1:]]; print('mask change per frame: median %.2f max %.2f at %s'%(np.median(d),max(d),[ks[i+1] for i in np.argsort(d)[-8:]]))
O=[]
for k in (1002,1005,1009,1014,1019,1024,1030,1036,1040,1046,1052,1058,1064,1070,1076,1082,1092,1104,1110,1118,1122,1128,1132,1136): a=A[k][...,None]; o=(F[k]*a+np.array([200,120,200])*(1-a))[60:].astype(np.uint8).copy(); cv2.putText(o,str(k),(8,34),0,1,(0,0,0),2); O.append(cv2.resize(o,(324,360),interpolation=cv2.INTER_AREA))
cv2.imwrite('projects/edit04/tmp/him4.jpg',np.vstack([np.hstack(O[i:i+8]) for i in range(0,24,8)]),[1,90])
