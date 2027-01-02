"""The plate again, now from its own upper and lower edge: the picture goes on across the edge, so inside against outside gives its strength exactly.  -> cl/msg.npz"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
X0,X1=700,1200; L=np.load('projects/edit04/cl/msg.npz')['L']; In,Out=[],[]
for k,f in rd(2644,2716,1,1920,1080):
    f=f[:,X0:X1].astype(np.float32); t=lambda a,b: f[a:b].mean(0)
    # straight line through the two outer samples is the guess for the inner one
    e1,i1,e0=t(348,351),t(358,361),t(338,341); In.append(i1); Out.append(e1+(e1-e0)*0)
    e1,i1=t(427,430),t(416,419); q=f[424:430].max(-1).mean(0)>250
    i1[q]=np.nan; i1[200:360]=np.nan if k>2690 else i1[200:360]; In.append(i1); Out.append(e1)
In,Out=np.array(In),np.array(Out); W=X1-X0; res=np.zeros((W,3,2)); 
def fit(x,y):
    m=np.isfinite(x)&np.isfinite(y); x,y=x[m],y[m]; g,o=.5,5.
    for _ in range(25): w=1/(1+((y-g*x-o)/8)**2); M=np.array([[(w*x*x).sum(),(w*x).sum()],[(w*x).sum(),w.sum()]]); g,o=np.linalg.solve(M,[(w*x*y).sum(),(w*y).sum()])
    return g,o
c=slice(210,320); print('centre:',[tuple(np.round(fit(Out[:,c,i].ravel(),In[:,c,i].ravel()),3)) for i in range(3)])
for i in range(3):
    x,y=Out[:,c,i].ravel(),In[:,c,i].ravel(); print('BGR'[i],[(a+10,round(float(np.nanmedian(y[(x>=a)&(x<a+20)])),1),int(((x>=a)&(x<a+20)).sum())) for a in range(0,250,20)])
for x in range(0,W,20):
    s=slice(max(x-8,0),x+8); print(X0+x,[tuple(np.round(fit(Out[:,s,i].ravel(),In[:,s,i].ravel()),2)) for i in range(3)])
