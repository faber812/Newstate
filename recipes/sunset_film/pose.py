"""Camera of the descent (source frames 40..210): two straight directions of the school give pitch and heading, tracked points of the yard give the place.
Ground is z=0, x and y run along the walls, the unit is the camera's height at frame 100 = 45 m.  -> t/pose.npz"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *; import math
FX,FY=990.,1210.; A,B=40,212
def R_(p,y):
    """world -> camera rows right, down, forward; p pitch below the horizon, y heading"""
    f=np.array([math.sin(y)*math.cos(p),math.cos(y)*math.cos(p),-math.sin(p)]); r=np.array([math.cos(y),-math.sin(y),0.]); return np.stack([r,np.cross(f,r),f])
HUD=np.load('projects/ny27/tmp/hud.npz')['T']; hud=cv2.dilate((cv2.resize(1-HUD.astype(np.float32),(W,H))>.10).astype(np.uint8),np.ones((9,9)))
fr=[f.copy() for f in rd(A,B)]; gr=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in fr]; lsd=cv2.createLineSegmentDetector()
def segs(g):
    s=lsd.detect(cv2.GaussianBlur(g,(0,0),1.))[0].reshape(-1,4); L=np.hypot(s[:,2]-s[:,0],s[:,3]-s[:,1]); s=s[L>70]; m=((s[:,:2]+s[:,2:])/2).astype(int); ok=hud[np.clip(m[:,1],0,H-1),np.clip(m[:,0],0,W-1)]==0; return s[ok]
def score(s,p,y):
    R=R_(p,y); a=np.stack([(s[:,0]-960)/FX,(s[:,1]-540)/FY,np.ones(len(s))],1); b=np.stack([(s[:,2]-960)/FX,(s[:,3]-540)/FY,np.ones(len(s))],1); n=np.cross(a,b); n/=np.linalg.norm(n,axis=1)[:,None]; L=np.hypot(s[:,2]-s[:,0],s[:,3]-s[:,1]); e=np.abs(n@R[:,:2]); e=np.minimum(e[:,0],e[:,1]); return float((L*np.exp(-(e/.006)**2)).sum())
def best(s,P,Y):
    v=[(score(s,p,y),p,y) for p in P for y in Y]; return max(v)
D=math.radians; res=[]
s=segs(gr[60]); v,p,y=best(s,np.arange(D(20),D(75),D(1.)),np.arange(0,D(90),D(1.)))
for st in (.25,.06): v,p,y=best(s,p+np.arange(-5,6)*D(st),y+np.arange(-5,6)*D(st))
print('frame 100: pitch %.2f heading %.2f, lines %d, share %.2f'%(math.degrees(p),math.degrees(y),len(s),v/np.hypot(s[:,2]-s[:,0],s[:,3]-s[:,1]).sum()))
PY={60:(p,y)}
for d in (1,-1):
    a,b=p,y; i=60+d*4
    while 0<=i<len(gr):
        s=segs(gr[i]); v,a,b=best(s,a+np.arange(-5,6)*D(.4),b+np.arange(-5,6)*D(.4)); v,a,b=best(s,a+np.arange(-4,5)*D(.1),b+np.arange(-4,5)*D(.1)); PY[i]=(a,b); res.append((A+i,round(math.degrees(a),2),round(math.degrees(b),2),round(v/np.hypot(s[:,2]-s[:,0],s[:,3]-s[:,1]).sum(),2))); i+=d*4
print(sorted(res)); np.save('projects/ny27/at/t/py.npy',np.array([(A+k,*v) for k,v in sorted(PY.items())]))
