"""Turn of the recorded camera from frame to frame, from the far scenery only.  python rot.py a b plain|zone -> cl/rot_a.npz: k, flow points kept; yaw step, pitch step (radians), zoom step
Corners are followed with LK both ways; a turn + zoom is fitted robustly with more weight for the sky and for what stands just under the skyline."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
RY=1080/1768*2
def skylow(g):
    """rough sky at 960x540 from a BGR frame: bright, not warm, joined to the top of the picture"""
    q=g.astype(np.float32)/255; mx,mn=q.max(-1),q.min(-1); L=q@np.float32([.11,.59,.3]); c=(L>.50)&(q[...,0]-q[...,2]>-.012)&((mx-mn)/(mx+.02)<.46); c[:3]|=c[3:6]; c=cv2.morphologyEx(c.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); c=cv2.morphologyEx(c,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); n,lb,st,_=cv2.connectedComponentsWithStats(c); k=(st[:,1]<8)&(st[:,4]>1500); k[0]=False; return k[lb]
def main(a,b,kind,fx=990.):
    T=np.load(f'projects/edit04/cl/tc_{kind}.npz')['big']; H=cv2.dilate(cv2.resize(T,(960,540),interpolation=cv2.INTER_AREA),np.ones((7,7),np.uint8))>20; H[300:,330:620]=True; H[215:300,60:330]=True; H[310:380,300:660]=True
    if kind=='zone': H[:,:110]=True; H[:,-110:]=True; H[-110:]=True
    cla=cv2.createCLAHE(6.,(12,8)); P=None; O=[]; fy=fx*RY/2*1.0
    for i,f in rd(a,b,1,960,540):
        s=skylow(f); g=cla.apply(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)); sky=s&~H; m=cv2.dilate(s.astype(np.uint8),np.ones((3,3),np.uint8)); band=(cv2.dilate(s.astype(np.uint8),np.ones((61,3),np.uint8))>0)&~s&~H
        if P is not None:
            pg,ps,pb=P; p0=[]; w=[]
            for mk,n,wt in ((ps,260,1.),(pb,260,1.)):
                e=cv2.erode(mk.astype(np.uint8),np.ones((5,5),np.uint8))
                if e.sum()<400: continue
                c=cv2.goodFeaturesToTrack(pg,n,.004,9,mask=e)
                if c is not None: p0.append(c); w.append(np.full(len(c),wt))
            if p0:
                p0=np.concatenate(p0).astype(np.float32); w=np.concatenate(w); q=dict(winSize=(21,21),maxLevel=4,criteria=(3,30,.01)); p1,o1,_=cv2.calcOpticalFlowPyrLK(pg,g,p0,None,**q); p2,o2,_=cv2.calcOpticalFlowPyrLK(g,pg,p1,None,**q); ok=(o1[:,0]>0)&(o2[:,0]>0)&(np.hypot(*(p2-p0)[:,0].T)<.7); u=p0[ok,0]*2; v=p1[ok,0]*2; w=w[ok]
                x0,y0=(u[:,0]-960)/fx,(u[:,1]-540)/(fx*RY/2); x1,y1=(v[:,0]-960)/fx,(v[:,1]-540)/(fx*RY/2); z=np.array([np.median(x1-x0),np.median(y1-y0),0.]) if len(u) else np.zeros(3); n=0
                # small turn: dx=a(1+x^2)+b x y+s x ; dy=a x y+b(1+y^2)+s y
                A=np.concatenate([np.stack([1+x0*x0,x0*y0,x0],1),np.stack([x0*y0,1+y0*y0,y0],1)]) if len(u)>5 else None; B=np.concatenate([x1-x0,y1-y0])
                if A is not None:
                    for it in range(25):
                        r=A@z-B; e=np.hypot(r[:len(u)],r[len(u):])*fx; W=w/(1+(e/(2.5 if it<8 else 1.))**2); W2=np.concatenate([W,W])[:,None]; z=np.linalg.solve((A*W2).T@A+np.eye(3)*1e-9,(A*W2).T@B)
                    n=int((e<1.5).sum())
                O.append((i-1,-z[0],z[1],z[2],n,len(u)))
            else: O.append((i-1,0,0,0,0,0))
        P=(g,sky,band)
    O=np.array(O); np.savez(f'projects/edit04/cl/rot_{a}.npz',o=O); print(a,b,'yaw sum %.1f deg, pitch sum %.1f deg, zoom %.3f'%(np.degrees(O[:,1].sum()),np.degrees(O[:,2].sum()),np.exp(O[:,3].sum())),'weak steps',[(int(r[0]),int(r[4]),int(r[5])) for r in O if r[4]<25][:40])
if __name__=='__main__': main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
