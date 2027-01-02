"""Room of the third kill: planes of wall, ceiling, floor, end wall in the units of Place('s3'), frame K0.  python wallgeo.py -> tmp/wg.jpg"""
import sys,os,subprocess,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from place import Place,RY
from studio.hdr import vf
W,H=1920,1080; K0=1010; P=Place('s3')
a_=np.radians(94.2); N=np.array([np.cos(a_),np.sin(a_),0.]); T=np.array([N[1],-N[0],0.]); OFF=13.254; ZC,ZF=1.0,-3.2          # wall: X@N=OFF, along T (right)
def live4k(k):
    q='projects/edit04/tmp/live4k_%d.png'%k
    if not os.path.exists(q): f=vf('projects/edit04/src.mp4'); subprocess.run(['ffmpeg','-v','error','-y','-ss','%.5f'%((k-.5)/60),'-i','projects/edit04/src.mp4','-frames:v','1','-vf',(f+',' if f else '')+'scale=3840:2160:flags=lanczos',q],check=True)
    return cv2.imread(q)
def px(X,cam):
    C,R,f=cam; q=(np.atleast_2d(X)-C)@np.asarray(R).T; return np.stack([W/2+f*q[:,0]/q[:,2],H/2+f*RY*q[:,1]/q[:,2],q[:,2]],1)
def wall(t,z): return N*OFF+T*np.asarray(t)[...,None]+np.array([0,0,1.])*np.asarray(z)[...,None]
if __name__=='__main__':
    O=[]
    for k in (1010,1018):
        f=live4k(k); f=cv2.resize(f,(W,H),interpolation=cv2.INTER_AREA); cam=P.cam(k); C=cam[0]; print(k,'camera to wall %.2f'%(OFF-C@N),'t of camera %.2f'%(C@T))
        for z,c in ((ZC,(0,255,255)),(ZF,(0,255,0))):
            t=np.linspace(-12,5,200); q=px(wall(t,np.full(200,z)),cam); q=q[q[:,2]>.2]; cv2.polylines(f,[np.int32(q[:,:2])],False,c,2)
        for t in range(-11,5): q=px(wall(np.full(2,float(t)),np.array([ZC,ZF])),cam); cv2.line(f,tuple(np.int32(q[0,:2])),tuple(np.int32(q[1,:2])),(255,0,255),1) if (q[:,2]>.2).all() else 0; cv2.putText(f,str(t),tuple(np.int32(q[0,:2]+[0,20])),0,.6,(255,0,255),2) if (q[:,2]>.2).all() else 0
        for z in (0.,-1.,-2.): t=np.linspace(-12,5,100); q=px(wall(t,np.full(100,z)),cam); q=q[q[:,2]>.2]; cv2.polylines(f,[np.int32(q[:,:2])],False,(255,0,255),1)
        O.append(f)
    cv2.imwrite('projects/edit04/tmp/wg.jpg',np.vstack(O)[::1,::1],[1,88])
    X=P.P; i=[j for j in range(len(P.k)) if 992<=P.k[j]<=1100]; seen=np.zeros(len(X),int)
    for j in i: seen[P.vis[j]]+=1
    Q=X[seen>=3]; s=Q@N; t=Q@T
    for lo,hi in ((-12,-6),(-6,-3),(-3,0),(0,3),(3,6)): m=(np.abs(s-OFF)<.35)&(t>lo)&(t<hi); print('wall points along %d..%d:'%(lo,hi),m.sum(),'median offset %.3f'%np.median(s[m]) if m.sum() else '')
    for nm,lo,hi in (('ceiling',.6,1.6),('floor',-3.6,-2.6)): m=(Q[:,2]>lo)&(Q[:,2]<hi)&(s<13.0)&(s>4); h,e=np.histogram(Q[m][:,2],np.arange(lo,hi,.04)); print(nm,[(round(e[q],2),int(h[q])) for q in np.argsort(-h)[:6]])
    m=(s<13)&(t<-6)&(t>-14); h,e=np.histogram(t[m],np.arange(-14,-6,.1)); print('end wall t',[(round(e[q],2),int(h[q])) for q in np.argsort(-h)[:6]])
