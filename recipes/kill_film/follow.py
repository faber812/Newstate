"""Where the enemy (or the place he fell) is in every recorded frame: keys by eye, optical flow of the ground around him between them.
KEYS[scene] = [segments of (source frame, x, y)], AT(scene, source position) -> (x, y). python follow.py scene... writes tmp/follow.json"""
import sys,os,json,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
from studio.video import frames
SRC='projects/drop01/src.mp4'; OUT='projects/film02/tmp/follow.json'
KEYS=dict(
 c2=[[(504,850,585),(515,866,507),(525,848,548),(537,905,470)],[(543,990,545),(570,960,560)]],
 c4=[[(1127,1010,620),(1140,948,560),(1150,960,510),(1160,735,540),(1170,936,530),(1184,870,610),(1190,846,640),(1200,970,440),(1210,890,430),(1225,1065,405)]],
 c5=[[(1440,960,560),(1445,932,575),(1460,912,556),(1480,916,447),(1501,1008,466)]],
 c6=[[(1754,1000,540),(1757,1025,560),(1770,1090,540),(1785,980,490),(1795,930,480)]],
 c7=[[(2050,985,440),(2055,985,470),(2065,800,520),(2074,940,520),(2077,960,520)]],
 c9=[[(2440,905,610),(2443,915,600),(2447,915,612),(2451,905,615),(2455,958,555),(2459,1000,490),(2465,995,430),(2470,985,395)]],
 c10=[[(2622,960,520),(2627,962,520),(2636,955,560)],[(2645,885,455),(2670,680,340),(2688,760,358)]],
 c11=[[(2868,960,520),(2873,957,505),(2890,1030,560),(2902,1010,540)],[(2910,960,520),(2928,1074,506)]],
 c12=[[(3070,960,500),(3074,950,490),(3080,955,545),(3086,985,560),(3096,985,545),(3110,960,470)],[(3122,860,560),(3130,860,560)]],
 c13=[[(3340,993,560),(3344,1003,556),(3350,978,555),(3356,967,563),(3362,970,602)],[(3368,869,488),(3374,685,428),(3380,647,396),(3392,603,394),(3404,551,381),(3410,495,375),(3428,150,330)]])
def flow(a,b,p,mask,box):
    """shift of the picture around p between two gray frames"""
    x,y=p; w,h=box; m=np.zeros_like(mask); x0,x1,y0,y1=[int(v) for v in (max(x-w,0),min(x+w,a.shape[1]),max(y-h,0),min(y+h,a.shape[0]))]
    if x1-x0<30 or y1-y0<30: return None
    m[y0:y1,x0:x1]=mask[y0:y1,x0:x1]; q=cv2.goodFeaturesToTrack(a,220,.004,5,mask=m)
    if q is None or len(q)<8: return None
    n,s,_=cv2.calcOpticalFlowPyrLK(a,b,q,None,winSize=(25,25),maxLevel=4); r,s2,_=cv2.calcOpticalFlowPyrLK(b,a,n,None,winSize=(25,25),maxLevel=4); ok=(s[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm(r-q,axis=-1)[:,0]<.8)
    if ok.sum()<8: return None
    M,i=cv2.estimateAffinePartial2D(q[ok],n[ok],ransacReprojThreshold=2.)
    if M is None or i.sum()<7: return None
    return M@np.array([x,y,1.])
def run(n,box=(150,120)):
    z=np.load('projects/film02/tmp/hud.npz'); hud=(cv2.resize(z['T'].astype(np.float32),(960,540))>.985).astype(np.uint8)*255; hud=cv2.erode(hud,np.ones((3,3),np.uint8)); hud[345:]=0; out={}
    for seg in KEYS[n]:
        a,b=seg[0][0],seg[-1][0]; G=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in frames(SRC,960,540,a/60-.004,b-a+1,fps=60)]; P={k:np.array([x,y],float)/2 for k,x,y in seg}; lost=0
        for (ka,_,_),(kb,_,_) in zip(seg[:-1],seg[1:]):
            q=[P[ka]]
            for k in range(ka,kb):
                r=flow(G[k-a],G[k-a+1],q[-1],hud,(box[0]//2,box[1]//2))
                if r is None: lost+=1; r=q[-1]+(P[kb]-P[ka])/(kb-ka)
                q.append(np.asarray(r))
            e=P[kb]-q[-1]
            for j,k in enumerate(range(ka,kb+1)): u=j/(kb-ka); out[k]=[float(v)*2 for v in q[j]+e*u]
            print(n,ka,kb,'drift taken out',np.round(e*2).astype(int).tolist(),'lost',lost)
    return out
_J=None
def AT(n,x):
    global _J
    if _J is None: _J=json.load(open(OUT))
    k=sorted(int(v) for v in _J[n]); X=[_J[n][str(v)] for v in k]; return float(np.interp(x,k,[v[0] for v in X])),float(np.interp(x,k,[v[1] for v in X]))
if __name__=='__main__':
    J=json.load(open(OUT)) if os.path.exists(OUT) else {}
    for n in sys.argv[1:]: J[n]={str(k):v for k,v in run(n).items()}; json.dump(J,open(OUT,'w'))
