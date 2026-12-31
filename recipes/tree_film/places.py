"""Where the numbers hang: for every kill the reference frame, the pose of the wall in it and what is wall and floor. World: x along the wall, y up, z out of the wall."""
import sys,numpy as np; sys.path[:0]=['projects/ny27']; from fx import pose,Kmat,FX,FY
def level(hy,p0,p1,camh,z=1.,y0=0.,flip=False):
    """horizon row hy, two picture points of a level line of the wall that lies y0 above the floor, camera camh above that line"""
    K=np.linalg.inv(Kmat(z)); a=(hy-540)/(FY*z); up=np.array([0,-1,a])/np.hypot(1,a); m=(p1[1]-p0[1])/(p1[0]-p0[0]+1e-9)
    if abs(m)<1e-6: d=np.array([1.,0,0])
    else: vx=p0[0]+(hy-p0[1])/m; d=K@[vx,hy,1.]; d-=up*(d@up); d/=np.linalg.norm(d)
    r=lambda p:K@[p[0],p[1],1.]; P0=r(p0); P0=P0*(-camh/(P0@up)); n=np.cross(d,up); n*=-np.sign(n@P0); 
    if np.linalg.det(np.stack([d,up,n],1))<0: d=-d
    R=np.stack([d,up,n],1); return R,P0-R@np.array([0,y0,0.])
def stand(hy,p0,camh,yaw=0.,z=1.):
    """a figure that stands on the floor at picture point p0 and faces the lens, turned by yaw degrees"""
    K=np.linalg.inv(Kmat(z)); a=(hy-540)/(FY*z); up=np.array([0,-1,a])/np.hypot(1,a); f=np.array([0,a,1])/np.hypot(1,a); rt=np.array([1.,0,0]); c,s=np.cos(np.radians(yaw)),np.sin(np.radians(yaw)); d=rt*c+f*s; n=np.cross(d,up); P0=K@[p0[0],p0[1],1.]; P0=P0*(-camh/(P0@up)); n*=-np.sign(n@P0)
    if np.linalg.det(np.stack([d,up,n],1))<0: d=-d
    return np.stack([d,up,n],1),P0
def q(quad,h,y0,x0=0.,z=1.): R,t,w=pose(quad,h,z,x0,y0); return R,t
# name: reference frame, window of frames, kill, pose, wall box x0,y0,x1,y1 (None: no real wall), floor box x0,z0,x1,z1, zoom
PL={
 'k1':dict(ref=400,win=(378,519),kill=378,pose=stand(-116,(960,400),2.2,2.),wall=None,floor=(-6,-3.5,6,5),z=1.),
 'k2':dict(ref=712,win=(706,824),kill=714,pose=q([(1090,388),(1500,376.6),(1500,1035),(1090,623)],2.4,0.),wall=(0.3,.05,9.5,2.4),floor=(-4,.2,9,3.2),z=1.),
 'k3':dict(ref=1200,win=(1190,1302),kill=1195,pose=q([(791,301),(1330,300),(1337,664),(790,664)],1.5,1.25),wall=(-2.6,.6,4.9,3.2),floor=(-4,.3,5,3.),z=1.),
 'k4':dict(ref=1560,win=(1536,1663),kill=1541,pose=stand(340,(1190,672),1.9,0.),wall=None,floor=(-5,-5,2,4.5),z=1.),
 'k5':dict(ref=1910,win=(1893,2045),kill=1875,pose=level(318,(700,812),(100,987),1.5),wall=(-9,.1,2.02,3.5),floor=(-5,-5.,7,3.2),z=1.),
 'k6':dict(ref=2190,win=(2164,2300),kill=2170,pose=q([(927,186),(1740,216),(1731,658),(921,634)],3.05,0.),wall=(-1.03,.05,9.,3.0),floor=(-.8,.3,12.,8.),z=1.,holes=((.07,-.2,1.1,2.0),(3.72,1.3,6.7,1.9)),deck=(-1.,2.26,.07)),
 'k7':dict(ref=2500,win=(2460,2600),kill=2466,pose=q([(842,102),(1497,124),(1497,799),(828,791)],3.05,0.),wall=(-1.03,.05,9.,3.0),floor=(-.8,.3,12.,8.),z=1.,holes=((.07,-.2,1.1,2.0),(3.72,1.3,6.7,1.9)),deck=(-1.,2.22,-.06)),
 'k8':dict(ref=3420,win=(3400,3519),kill=3405,pose=q([(312,318),(1370,262),(1370,648),(312,627)],1.6,1.0),wall=(-3,.1,11.3,3.6),floor=(-3,.3,9,3.),z=1.,track=(-3,.1,11.3,3.6),holes=((.02,1.0,2.2,2.62),(4.09,1.0,6.27,2.62),(7.74,1.0,9.92,2.62))),        # what is seen through the windows lies behind the wall
 'k9':dict(ref=3745,win=(3727,3850),kill=3732,pose=level(359,(800,590),(130,1010),.787,y0=1.2),wall=(-9,1.25,9,2.9),floor=None,z=1.),
 'k10':dict(ref=4060,win=(4022,4100),kill=4028,pose=level(-475,(1160,245),(1920,660),2.4),wall=(-9,.05,9,2.6),floor=(-9,.2,9,5.),z=1.),
}
if __name__=='__main__':
    import cv2; from studio.video import frames; from fx import proj; O=[]
    for n,p in PL.items():
        R,t=p['pose']; k=p['ref']; f=next(iter(frames('projects/ny27/src.mp4',1920,1080,k/60-.004,1,fps=60)))[...,::-1].copy(); c=-R.T@t
        for i in range(-20,21):
            for a,b,col in (((i*.5,0,0),(i*.5,3,0),(0,255,255)),((-8,i*.5,0),(8,i*.5,0),(0,255,255)) if 0<=i<=6 else (None,None,None),((i*.5,0,0),(i*.5,0,4),(255,160,0))):
                if a is None: continue
                u=np.linspace(0,1,60)[:,None]; q_=np.array(a)*(1-u)+np.array(b)*u; pp,z=proj(q_,R,t,p['z']); 
                for m in range(59):
                    if min(z[m],z[m+1])>.25: cv2.line(f,tuple(np.int32(np.clip(pp[m],-4000,6000))),tuple(np.int32(np.clip(pp[m+1],-4000,6000))),col,2 if i==0 else 1,cv2.LINE_AA)
        cv2.putText(f,f'{n} {k} cam {c.round(1)}',(20,1000),0,1.2,(0,255,0),3); O.append(cv2.resize(f,(960,540),interpolation=cv2.INTER_AREA)); print(n,'camera',c.round(2))
    cv2.imwrite('projects/ny27/tmp/v0.jpg',np.vstack([np.hstack(O[i:i+3]) if len(O[i:i+3])==3 else np.hstack(O[i:i+3]+[O[0]*0]*(3-len(O[i:i+3]))) for i in range(0,len(O),3)]),[1,88])
