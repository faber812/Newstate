"""Kill 2: the man who is thrown out of the jeep. python thrown.py  -> tmp/mask/c2/NNNNN.png (he alone, 1920x1080) and tmp/mask/c2man.npz (his cut-out).
The game does not draw him for ten frames after the hit (507..516); there his cut-out of frame 517 flies from the seat to the place where he lands."""
import sys,os,shutil,cv2,numpy as np; sys.path[:0]=['projects/film02','.','projects/film02/lab/t']
from studio.video import frames; from follow import AT
SRC='projects/drop01/src.mp4'; M='projects/film02/tmp/mask/'; X0=517
SMALL={543:(-63,-16,10,16),544:(-41,-14,8,15),545:(-26,-12,7,12),546:(-14,-11,6,10),547:(-3,-11,5,8),548:(10,-9,5,8),549:(18,-9,5,8),550:(24,-8,5,8),551:(32,-7,5,8),552:(33,-8,5,8),553:(42,-9,5,8)}   # after the scope closes: from the followed point, width, height
def way(x):
    """middle of the flying cut-out and its lean at source position x"""
    from fall import pchip
    K=np.array([506.5,507.5,509.5,513,517.]); P=np.array([(-16,-48),(-62,-112),(-98,-146),(-128,-160),(692-833.6,366-521.5)]); j=AT('c2',x); u=float(np.clip((x-506.5)/7.5,0,1)); return j[0]+float(pchip(K,P[:,0],x)),j[1]+float(pchip(K,P[:,1],x)),-38.*(1-u*u*(3-2*u))
_z=None
def fly(x):
    """colour and cover of the flying man on a 1920x1080 picture"""
    global _z
    if _z is None: q=np.load(M+'c2man.npz'); _z=(q['c'].astype(np.float32),q['a'].astype(np.float32)/255)
    c,a=_z; h,w=a.shape; X,Y,r=way(x); A=cv2.getRotationMatrix2D((w/2,h/2),r,1.); A[:,2]+=[X-w/2,Y-h/2]; m=cv2.warpAffine(a,A,(1920,1080),flags=cv2.INTER_LINEAR); p=cv2.warpAffine(c*a[...,None],A,(1920,1080),flags=cv2.INTER_LINEAR); return p,m
if __name__=='__main__':
    from c2men import cut,at
    Q={}; F={}
    for i,f in enumerate(frames(SRC,1920,1080,X0/60-.004,26,fps=60)):
        k=X0+i; x,y=at(k); a,L,_=cut(f,x,y); R=80; full=np.zeros((1080+2*R,1920+2*R),np.float32); x,y=int(round(x)),int(round(y)); z=lambda q:cv2.resize(q.astype(np.float32),(2*R,2*R),interpolation=cv2.INTER_AREA); full[y:y+2*R,x:x+2*R]=z(a); bar=np.zeros_like(full); bar[y:y+2*R,x:x+2*R]=z(L); Q[k]=(full[R:-R,R:-R],bar[R:-R,R:-R]); F[k]=f.copy()
    if os.path.isdir(M+'c2') and not os.path.isdir(M+'c2_jeep'): shutil.move(M+'c2',M+'c2_jeep')
    shutil.rmtree(M+'c2',ignore_errors=True); os.makedirs(M+'c2')
    for k in Q:
        o=0;W=0; x,y=at(k)
        for j,q in ((-2,.45),(-1,.9),(0,1.6),(1,.9),(2,.45)):
            if k+j in Q: u,v=at(k+j); m,b=Q[k+j]; T=np.float32([[1,0,x-u],[0,1,y-v]]); m=cv2.warpAffine(m,T,(1920,1080)); b=cv2.warpAffine(b,T,(1920,1080)); o=o+q*m*(1-b); W=W+q*(1-b)
        m=np.clip((o/np.maximum(W,.2)-.32)/.36,0,1)*(1-np.clip(Q[k][1],0,1)); cv2.imwrite(f'{M}c2/{k:05d}.png',(m*255).astype(np.uint8),[16,3])
        if k==X0: X,Y=int(x),int(y); s=(slice(Y-70,Y+70),slice(X-60,X+60)); a=cv2.GaussianBlur(np.clip(Q[k][0],0,1),(0,0),.8); np.savez_compressed(M+'c2man.npz',c=F[k][s],a=(a[s]*255).astype(np.uint8)); print('cut-out',a[s].sum())
    yy,xx=np.mgrid[0:1080,0:1920]
    for k,(dx,dy,w,h) in SMALL.items(): X,Y=AT('c2',k); d=((xx-X-dx)/(w*.62))**2+((yy-Y-dy)/(h*.62))**2; cv2.imwrite(f'{M}c2/{k:05d}.png',(np.clip(1.5-d,0,1)*235).astype(np.uint8),[16,3])
    print(len(os.listdir(M+'c2')),'masks')
