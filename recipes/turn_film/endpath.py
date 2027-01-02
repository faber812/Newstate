"""Camera of the closing flight.  cam(i) -> C,R,f for film frame i; python endpath.py -> cl/cams.json for Blender"""
import sys,json,numpy as np; sys.path[:0]=['projects/edit04','.']
from hill2 import P,RY
from hlook import R_
T0,T1=2520,2604
C1=np.array([-3.3,8.2,3.3]); Y1,P1,F1=-8.,4.2,1110.
def sm(t): t=np.clip(t,0,1); return t*t*t*(t*(6*t-15)+10)
def yp(R): f=R[2]; return np.degrees(np.arctan2(f[0],f[1])),np.degrees(np.arcsin(f[2]))
_c0,_r0,_f0=P.cam(4456); _y0,_p0=yp(_r0)
VEL=(P.cam(4462)[0]-P.cam(4444)[0])/18.; VEL[2]=0
def live(i): return _c0+VEL*(i+1937-4456),_r0,_f0
def cam(i):
    """leaves with the speed of the run, goes up, comes to rest, then a slow push"""
    n=i-(T0-1); t=n/(T1-T0+1); up=sm(min(t*1.22,1)); go=sm(t); d=max(i-T1+14,0)/60.; d=d*d/(d+.7); L=_c0+VEL*(26*(1-np.exp(-max(n,0)/26.)) if n>0 else n)
    C=L*(1-go)+C1*go; C=np.array([C[0],C[1],_c0[2]*(1-up)+C1[2]*up])+np.array([.05,.17,.0])*d
    return C,R_(_y0*(1-go)+Y1*go,_p0*(1-go)+P1*go),_f0*(1-go)+F1*go
if __name__=='__main__':
    json.dump({i:[list(map(float,c)),np.asarray(r).tolist(),float(f)] for i in range(2515,3006) for c,r,f in [cam(i)]},open('projects/edit04/cl/cams.json','w')); json.dump(RY,open('projects/edit04/cl/cams_ry.json','w')); print('yaw pitch of 4456',_y0,_p0,_c0,_f0,'RY',RY)
    R=np.asarray(cam(2700)[1]); print(yp(R))
