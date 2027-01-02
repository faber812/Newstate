"""The bridge after kill 7 as geometry: vanishing point, arches at equal distances.  arch1.py -> tmp/ar3.jpg"""
import sys,cv2,numpy as np; from scipy.optimize import least_squares
C0=np.array([[415,160],[430,128],[447,120],[473,107],[513,88],[540,79],[597,74],[650,71],[720,66],[793,63],[870,65],[947,70],[1000,75],[1047,81],[1097,100],[1140,117],[1160,133],[1170,157]],float)   # lower edge of arch 0 in the plate
C1=np.array([[610,190],[627,180],[663,165],[713,156],[797,152],[840,150],[997,163],[1033,173],[1067,187],[1083,203]],float)
C2=np.array([[687,227],[697,215],[733,203],[780,197]],float)
R=np.array([[1175,97],[1087,177],[1051,204],[1024,227],[1010,239],[997,249],[989,257]],float); L=np.array([[415,100],[600,170],[683,208],[737,227]],float)
def near(p,c):
    a,b=c[:-1],c[1:]; d=b-a; t=np.clip(((p[:,None]-a)*d).sum(-1)/(d*d).sum(-1),0,1); q=a+t[...,None]*d-p[:,None]; n=(q*q).sum(-1); i=n.argmin(1); return q[np.arange(len(p)),i]
def f(p):
    vx,vy,d,rx,ry,lx,ly=p; v=np.array([vx,vy]); k=np.arange(len(R)); a=np.stack([vx+rx/(1+k*d),vy+ry/(1+k*d)],-1)-R; k=np.arange(len(L)); b=np.stack([vx+lx/(1+k*d),vy+ly/(1+k*d)],-1)-L
    e1=near(C1,v+(C0-v)/(1+d)); e2=near(C2,v+(C0-v)/(1+2*d)); c1=[(vy-(318+(870-vx)*.1977)),(vy-(345+(vx-1010)*.615))]
    return np.r_[a.ravel(),b.ravel(),e1.ravel(),e2.ravel(),np.array(c1)*.6]
s=least_squares(f,[935,305,.5,250,-220,-510,-220],loss='soft_l1',f_scale=2); print('vx vy d/z0 rx ry lx ly',s.x.round(3)); print(s.fun.round(1))
if __name__=='__main__':
    a=cv2.imread('projects/bad05/tmp/brp.png'); b=cv2.resize(a[0:330,380:1240],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC); v=s.x[:2]; d=s.x[2]
    for k in range(0,13): c=v+(C0-v)/(1+k*d); cv2.polylines(b,[np.int32((c-[380,0])*3)],False,[(0,255,255),(0,255,0),(255,128,255)][k%3],1,cv2.LINE_AA)
    cv2.imwrite('projects/bad05/tmp/ar3.jpg',b,[1,92])
