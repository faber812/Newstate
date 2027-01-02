"""Plane of the roof from the solved points of the place: most points within 3 cm of one plane.  python roofplane.py -> cl/roof.npz (n normal, c centre)"""
import sys; sys.path[:0]=['projects/edit04','.']
import numpy as np,cv2
from place import Place
p=Place('r4'); k=1753; poly=np.array([(734,239),(514,481),(18,848),(18,1065),(1615,1065),(1267,707),(762,239)],np.float32)   # the roof in frame 1753, by hand
seen=np.unique(np.concatenate([p.vis[i] for i in range(len(p.k)) if 1738<=p.k[i]<=1760])); X=p.P[seen]; q=p.proj(X,k)
Y=X[np.array([cv2.pointPolygonTest(poly.reshape(-1,1,2),(float(a),float(b)),False)>0 for a,b in q[:,:2]])&(q[:,2]>.3)]
r=np.random.default_rng(0); best=(0,None)
for _ in range(4000):
    a=Y[r.choice(len(Y),3,replace=False)]; n=np.cross(a[1]-a[0],a[2]-a[0]); L=np.linalg.norm(n)
    if L<1e-4: continue
    d=np.abs((Y-a[0])@(n/L))<.03
    if d.sum()>best[0]: best=(d.sum(),d)
Z=Y[best[1]]; c=Z.mean(0); n=np.linalg.svd(Z-c)[2][2]; n*=np.sign(n[2]); np.savez('projects/edit04/cl/roof.npz',n=n,c=c); print('points',len(Y),'on the plane',best[0],'slope %.1f deg'%np.degrees(np.arccos(n[2])))
