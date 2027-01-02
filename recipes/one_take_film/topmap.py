"""The bunker's floor seen from above, gathered from all frames: where the floor is and where walls stand.
python topmap.py acc p/n | python topmap.py see"""
import sys,cv2,numpy as np
sys.path[:0]=['/home/user/Newstate/projects/bad05','/home/user/Newstate']
from lit2 import *
from sheet import rd
Q=24; TX0,TX1,TY0,TY1=-34,28,-12,24; NX,NY=(TX1-TX0)*Q,(TY1-TY0)*Q; T=P+'trk/'
def floorxy(p,H=540,W=960):
    v,u=np.mgrid[0:H,0:W]; s=1920/W; x=((u+.5)*s-960)/FX; y=((v+.5)*s-540)/FY; c,sn,cr,sr=np.cos(p[1]),np.sin(p[1]),np.cos(p[2]),np.sin(p[2]); x,y=x*cr-y*sr,x*sr+y*cr; g=y*c+sn; t=np.where(g>1e-3,p[5]/np.maximum(g,1e-3),1e3); f=(c-y*sn)*t; a=x*t; cw,sw=np.cos(p[0]),np.sin(p[0]); return p[3]+a*cw+f*sw,p[4]-a*sw+f*cw,t
if __name__=='__main__' and sys.argv[1]=='acc':
    i,n=map(int,sys.argv[2].split('/')); ks=[k for k in range(5088,5417,2)][i::n]; N=np.zeros((NY,NX),np.float32); F=N.copy(); C=np.zeros((NY,NX,3),np.float32); D={}
    for k,f in rd(5088,5417,2,960,540):
        if k not in ks: continue
        p=pose(k); d=np.load(P+f'dp/{k}.npy').astype(np.float32); hd=T6.hud(k); hd[255:,270:525]=True; c,iz,sc,sh=calib(d,hd,p)
        X,Y,t=floorxy(p); ok=(~hd)&(t<26)&(X>TX0)&(X<TX1-.1)&(Y>TY0)&(Y<TY1-.1); inv=d*c[0]+c[1]; g=f.astype(np.float32); ch=(g[...,0]-g[...,2])/np.maximum(g.mean(-1),8); m=(np.abs(inv-iz)<.004+.05*iz)&ok&(sc>.42)
        j=((Y[ok]-TY0)*Q).astype(int),((X[ok]-TX0)*Q).astype(int); np.add.at(N,j,1); j=((Y[m]-TY0)*Q).astype(int),((X[m]-TX0)*Q).astype(int); np.add.at(F,j,1); np.add.at(C,j,g[m])
    np.savez(T+f'top{i}.npz',N=N,F=F,C=C)
if __name__=='__main__' and sys.argv[1]=='see':
    N=F=C=0
    for i in range(4): z=np.load(T+f'top{i}.npz'); N=N+z['N']; F=F+z['F']; C=C+z['C']
    np.savez(T+'top.npz',N=N,F=F,C=C); R=F/np.maximum(N,1); col=C/np.maximum(F,1)[...,None]; col[F<2]=[60,0,0]; r=cv2.applyColorMap((np.clip(R,0,1)*255).astype(np.uint8),cv2.COLORMAP_VIRIDIS); r[N<2]=0
    o=np.vstack([col.astype(np.uint8),r]); o=cv2.resize(o,None,fx=2.4,fy=2.4,interpolation=cv2.INTER_AREA)
    for h in (0,NY):
        for x in range(TX0,TX1,2): q=(int((x-TX0)*Q*2.4),int(h*2.4)); cv2.line(o,(q[0],q[1]),(q[0],q[1]+int(NY*2.4)),(90,90,90) if x%10 else (0,200,255),1); cv2.putText(o,str(x),(q[0]+2,q[1]+12),0,.4,(0,255,255),1)
        for y in range(TY0,TY1,2): q=int((h+(y-TY0)*Q)*2.4); cv2.line(o,(0,q),(o.shape[1],q),(90,90,90) if y%10 else (0,200,255),1); cv2.putText(o,str(y),(2,q-2),0,.4,(0,255,255),1)
    cam=CAM
    for h in (0,NY):
        for k in range(0,len(cam),4): cv2.circle(o,(int((cam[k][3]-TX0)*Q*2.4),int((h+(cam[k][4]-TY0)*Q)*2.4)),3,(0,0,255),-1)
    cv2.imwrite(P+'tmp/top.jpg',o,[1,92]); print(o.shape)
