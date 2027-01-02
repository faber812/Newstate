"""World of the frozen explosion. Frame 686: camera at (0,0,h), X right, Y forward, Z up, street Z=0.  st_geo.py -> cl/st_d686.npy, tmp/sg1.jpg (street from above for a few horizon rows)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
W,H=1920,1080; RY=1080/884; F0=1395.; K0=686; HOR,SL,KV=180.,.048,.007528
def frame(hor,c=None,a=None):
    """camera of 686 for a street whose horizon is at row hor (x=960) with slope a: R (world->cam rows right,down,forward), h in units of the inverse map"""
    n=np.array([-a*F0 if a else 0.,-1.*F0*RY,-(540.-hor)]); n/=np.linalg.norm(n)          # up vector in camera axes (x right, y down, z forward)
    z=np.array([0,0,1.]); f=z-n*(z@n); f/=np.linalg.norm(f); r=np.cross(f,n); return np.stack([r,f,n],1)          # columns: camera axes of world X,Y,Z  -> R[cam,world]
def project(P,C,R,f,w=W,h=H):
    q=(np.asarray(P)-C)@R.T; s=w/W; return np.stack([w/2+f*s*q[...,0]/q[...,2],h/2+f*s*RY*q[...,1]/q[...,2],q[...,2]],-1)
R0=frame(HOR,a=SL); _n=np.array([-SL*F0,-F0*RY,-(540.-HOR)]); HG=1/(KV*np.linalg.norm(_n)); C0=np.array([0,0,HG])
def ground(x,y,R=R0,C=C0,f=F0):
    """street point seen at pixel x,y (1920x1080) of a camera"""
    d=np.stack([(np.asarray(x,float)-W/2)/f,(np.asarray(y,float)-H/2)/(f*RY),np.ones_like(np.asarray(x,float))],-1)@R; t=-C[2]/d[...,2]; return np.where((t>0)[...,None],C+d*t[...,None],np.nan)
if __name__=='__main__':
    import dep
    from wallgeo import live4k
    from zone import dz
    I=live4k(K0); s=dz(cv2.resize(I,(W,H),interpolation=cv2.INTER_AREA)); d,_=dep.fine(s[...,::-1],630,(2,3),4); d=cv2.resize(d.astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC); np.save('projects/edit04/cl/st_d686.npy',d); m=cv2.medianBlur(d,5)
    P=[[(1200,425),(1560,425),(1560,640),(1240,640)],[(300,690),(620,660),(620,760),(260,820)],[(1180,560),(1400,690),(1500,690),(1560,560)]]; M=np.zeros((H,W),np.uint8); [cv2.fillPoly(M,[np.int32(p)],1) for p in P]; y,x=np.where(M>0); v=m[y,x]; A=np.stack([x-960,y-540,np.ones_like(x)],1).astype(float); w=np.ones(len(x))
    for _ in range(25): c=np.linalg.lstsq(A*w[:,None],v*w,rcond=None)[0]; r=v-A@c; q=1.48*np.median(np.abs(r))+1e-6; w=1/np.sqrt(1+(r/(1.5*q))**2)
    print('street in the map: v = %.6f*(x-960) + %.6f*(y-540) + %.4f, spread %.3f'%(*c,q),'| horizon without a shift at row %.0f'%(540-c[2]/c[1]),'slope %.4f'%(-c[0]/c[1])); O=[]
    for hor in (160,185,210,235):
        R=frame(hor); hgt=1/np.hypot(F0*RY,540-hor)*F0*RY/c[1]/F0/RY          # z at row y is h/((y-hor)*cos/f..): v=(y-hor)*c1  ->  h
        X,Y=np.meshgrid(np.linspace(-.30,.50,800),np.linspace(.95,.15,800)); p=project(np.stack([X,Y,0*X],-1),np.array([0,0,hgt]),R,F0); o=cv2.remap(s,p[...,0].astype(np.float32),p[...,1].astype(np.float32),cv2.INTER_LINEAR,borderValue=(40,0,40)); cv2.putText(o,'horizon %d h %.4f'%(hor,hgt),(10,40),0,1,(0,255,255),2); O.append(o)
    cv2.imwrite('projects/edit04/tmp/sg1.jpg',np.vstack([np.hstack(O[:2]),np.hstack(O[2:])]),[1,90])
