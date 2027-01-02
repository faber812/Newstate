"""His window seen by a camera of my lens standing at the same place, turned by yaw (right) and pitch.  Pure turn, no parallax: exact."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
FB=957.; CB=(511.,483.); FA=1004.
def his(a,b=None,s=1):
    """his recorded window, 1080x942 native points"""
    for i,f in rd(a,b or a+1,s,2346,1080): yield i,f[66:1008,633:1713]
def R(yaw,pit=0,rol=0):
    y,p,r=np.radians([yaw,pit,rol]); Ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]]); Rx=np.array([[1,0,0],[0,np.cos(p),-np.sin(p)],[0,np.sin(p),np.cos(p)]]); Rz=np.array([[np.cos(r),-np.sin(r),0],[np.sin(r),np.cos(r),0],[0,0,1]]); return Ry@Rx@Rz
def H(yaw,pit=0,rol=0,W=1920,HH=1080,f=FA):
    """his native points -> film points"""
    K=np.array([[FB,0,CB[0]],[0,FB,CB[1]],[0,0,1]]); N=np.array([[f,0,960],[0,f*1080/884,540],[0,0,1]]); S=np.diag([W/1920,HH/1080,1]); return S@N@R(yaw,pit,rol).T@np.linalg.inv(K)
if __name__=='__main__':
    O=[]
    for i in map(int,sys.argv[3:]):
        for j,g in his(i):
            for yaw in map(float,sys.argv[2].split(',')): o=cv2.warpPerspective(g,H(yaw,0),(1920,1080),flags=cv2.INTER_LANCZOS4); cv2.putText(o,f'{i} yaw {yaw}',(20,60),0,1.4,(0,255,255),3); O.append(cv2.resize(o,(960,540),interpolation=cv2.INTER_AREA))
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,90])
