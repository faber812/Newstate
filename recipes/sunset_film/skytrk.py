"""How the far land under the sky turns from frame to frame: python skytrk.py a b -> t/skytrk_a.npz (k, yaw step, pitch step in radians, how many points agree)
Only textured points close to the skyline count, so roofs and walls near the camera do not pull the sky with them."""
import sys,math; sys.path[:0]=['projects/ny27/at']; from base import *
FX,FY=990.,1210.; T=np.load('projects/ny27/at/t/trk.npy'); HUD=np.load('projects/ny27/tmp/hud.npz')['T'].astype(np.float32); HUD=cv2.dilate((cv2.resize(1-HUD,(960,540))>.12).astype(np.uint8),np.ones((9,9),np.uint8))>0
D=cv2.DISOpticalFlow_create(1); Y,X=np.mgrid[0:540,0:960].astype(np.float32)*2+1
def skyline(f):
    """height of the skyline in every column (picture rows), nan where the column has no sky; f is 960x540 rgb"""
    g=f.astype(np.float32)/255; mx,mn=g.max(-1),g.min(-1); L=g@np.float32([.3,.59,.11]); b=cv2.GaussianBlur(g,(0,0),2.); c=((L>.56)&((mx-mn)/(mx+.02)<.24)&(b[...,2]-b[...,0]>.004))|(HUD&(L>.4)); c=cv2.morphologyEx(c.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,lb,st,_=cv2.connectedComponentsWithStats(c); keep=(st[:,1]<6)&(st[:,4]>2500); keep[0]=False; return keep[lb]
def main(a,b):
    p=None; O=[]
    for k,f in zip(range(a,b),rd(a,b,960,540)):
        g=cv2.cvtColor(f,cv2.COLOR_RGB2GRAY); s=skyline(f)
        if p is not None:
            g0,s0=p; F=D.calc(g0,g,None); B=D.calc(g,g0,None); fx,fy=F[...,0],F[...,1]; bx=cv2.remap(B,(X-1)/2+fx,(Y-1)/2+fy,cv2.INTER_LINEAR); e=np.hypot(fx+bx[...,0],fy+bx[...,1])
            near=cv2.dilate(s0.astype(np.uint8),np.ones((45,25),np.uint8),anchor=(12,44))>0; gx=np.abs(cv2.Sobel(g0,cv2.CV_32F,1,0))+np.abs(cv2.Sobel(g0,cv2.CV_32F,0,1)); m=near&~cv2.erode(s0.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&~HUD&(gx>60)&(e<1.2); n=int(m.sum())
            if n>250:
                x0,y0=(X[m]-960)/FX,(Y[m]-540)/FY; x1,y1=(X[m]+2*fx[m]-960)/FX,(Y[m]+2*fy[m]-540)/FY; A0,A1=np.arctan(x0),np.arctan(x1); E0,E1=np.arctan(y0*np.cos(A0)),np.arctan(y1*np.cos(A1)); dy,dp=A0-A1,E1-E0; my,mp=np.median(dy),np.median(dp)
                for it in range(6): w=np.exp(-((dy-my)**2+(dp-mp)**2)/(2*(.004 if it<3 else .002)**2))+1e-9; my,mp=(dy*w).sum()/w.sum(),(dp*w).sum()/w.sum()
                O.append((k-1,my,mp,n,float((w>.6).mean())))
            else: O.append((k-1,np.nan,np.nan,n,0.))
        p=(g,s)
    np.savez(f'projects/ny27/at/t/skytrk_{a}.npz',d=np.float64(O))
if __name__=='__main__': main(int(sys.argv[1]),int(sys.argv[2]))
