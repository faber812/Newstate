"""Planes of the room from the lines seen in frame 1002.  from wallfit import G  (N,T,OFF,ZT,ZB,TR,TL,cam=(C,R,f))"""
import sys,json,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from place import RY
W,H=1920,1080; K0=1002; Q='projects/edit04/cl/wallfit.json'; F0=984.
def rotm(yaw,pitch,roll):
    """rows: right, down, forward; yaw measured to the left of +Y"""
    y,p,r=np.radians([yaw,pitch,roll]); f=np.array([-np.sin(y)*np.cos(p),np.cos(y)*np.cos(p),np.sin(p)]); r0=np.cross(f,[0,0,1.]); r0/=np.linalg.norm(r0); d0=np.cross(f,r0); return np.stack([r0*np.cos(r)+d0*np.sin(r),d0*np.cos(r)-r0*np.sin(r),f])
def px(X,cam):
    C,R,f=cam; q=(np.atleast_2d(X)-C)@np.asarray(R).T; return np.stack([W/2+f*q[:,0]/q[:,2],H/2+f*RY*q[:,1]/q[:,2],q[:,2]],1)
class Geo:
    """the wall is the plane y=0 seen from y=-D; x runs right along it, z up, camera at x=0,z=0"""
    D=4.57
    def __init__(s,p): s.N=np.array([0,1.,0]); s.T=np.array([1.,0,0]); s.OFF=0.; s.p=p; s.ZT,s.ZB,s.TR=p[3:6]; s.TL=p[6]; s.cam=(np.array([0.,-s.D,0.]),rotm(p[0],p[1],p[2]),p[7])
    def w(s,t,z): t=np.asarray(t,float); z=np.asarray(z,float); return np.stack([t,t*0,z],-1)
def fit():
    from scipy.optimize import least_squares
    ce=[(0,242),(300,207.5),(1500,51)]; ba=[(0,957),(300,1025)]; co=[(1722,50),(1718,190),(1718,900)]; door=[(986,314),(1337,294),(985,977),(1332,1030)]; win=[(267,364),(269,827)]
    def res(p,full=False):
        g=Geo([p[0],p[1],p[2],p[3],p[4],p[5],-9.,p[13]]); t1,t2,z1,z2,t3,z3,z4=p[6:13]; o=[]
        for pts,z in ((ce,g.ZT),(ba,g.ZB)):
            a,b=px(g.w(np.array([-3.,2.]),np.array([z,z])),g.cam)[:,:2]; n=np.array([b[1]-a[1],a[0]-b[0]]); n/=np.linalg.norm(n); o+=list((np.array(pts,float)-a)@n)
        a,b=px(g.w(np.array([g.TR]*2),np.array([.5,-2.])),g.cam)[:,:2]; n=np.array([b[1]-a[1],a[0]-b[0]]); n/=np.linalg.norm(n); o+=list((np.array(co,float)-a)@n)
        q=px(g.w(np.array([t1,t2,t1,t2]),np.array([z1,z1,z2,z2])),g.cam)[:,:2]; o+=list((q-np.array(door,float)).ravel()); q=px(g.w(np.array([t3,t3]),np.array([z3,z4])),g.cam)[:,:2]; o+=list((q-np.array(win,float)).ravel()); o.append((p[13]-F0)*.02); return np.array(o)
    r=least_squares(res,[13.,0.,0.,1.5,-2.6,2.1,-.95,.35,.7,-2.1,-4.,.7,-1.6,F0]); p=r.x; print('yaw %.2f pitch %.2f roll %.2f  ceiling %.3f floor %.3f right %.3f  f %.1f'%(p[0],p[1],p[2],p[3],p[4],p[5],p[13])); print('door',np.round(p[6:10],3),'window right',np.round(p[10:13],3)); print('errors px',np.round(r.fun,1)); json.dump(list(p[:6])+[-11.,p[13]],open(Q,'w'))
if __name__=='__main__': fit()
if os.path.exists(Q):
    _p=json.load(open(Q)); G=Geo(_p) if len(_p)==8 else None
