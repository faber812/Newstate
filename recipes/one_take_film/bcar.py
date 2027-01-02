"""My car out of his frames, put back to the moment of my frame 460 and drawn from any camera."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from duel import Duel,CB,RY
from mesh5 import raster
from field import lens
Z='projects/bad05/trk/p2/z/'; MID=np.array([-.09,.69,3.2]); KX,KY,Y0=1920/1080,1920/1080*1.222,290.
HBF=[(0,0,180,70),(0,135,145,210),(1735,55,1870,195),(1275,0,1420,50),(1335,225,1470,325),(1288,325,1394,615),(1370,350,1545,500),(1410,484,1722,582),(260,815,445,1050)]
def hudb(grow=3):
    """his buttons in film points"""
    m=np.zeros((1080,1920),np.uint8)
    for x0,y0,x1,y1 in HBF: m[max(0,y0-grow):y1+grow,max(0,x0-grow):x1+grow]=1
    return m
def P(W,k,mid=MID): C,R,f=W.cam('a',k); return mid@R+C
# where his picture puts the middle of my car, against my own camera's word: smooth line through 1188..1199
OFF={1181:(.1,.3,0),1188:(0.,.38,.03),1190:(-.15,.53,.01),1193:(-.55,.55,-.04),1196:(-.5,.55,0.),1199:(-.45,.6,0.)}
def off(k): K=sorted(OFF); return np.array([np.interp(k,K,[OFF[q][i] for q in K]) for i in range(3)])
def fix(W):
    import json; return np.array(json.load(open('projects/bad05/trk/p2/caralign.json'))['d'])@W.cam('a',460)[1]
def points(W,k):
    """his frame k as points: P (471x540x3), U,V film coordinates, masks my/his at that size"""
    inv=np.load(Z+f'b_{k:05d}.npy').astype(np.float32); C,R,f=W.cam('b',k); h,w=inv.shape; u,v=np.meshgrid((np.arange(w)+.5)*2-.5,(np.arange(h)+.5)*2-.5); z=1/np.maximum(inv,1e-3); q=np.stack([(u-CB[0])/f*z,(v-CB[1])/f*z,z],-1).astype(np.float32); return q@R.astype(np.float32)+C.astype(np.float32),((u+.5)*KX-.5).astype(np.float32),((v+.5-Y0)*KY-.5).astype(np.float32),z
def masks(k,shape=(471,540)):
    M=np.load(f'projects/bad05/trk/p2/m/b_{k:05d}.npz'); T=np.float32([[1/KX/2,0,0],[0,1/KY/2,Y0/2]]); return [cv2.warpAffine(cv2.resize(M[n],(1920,1080)),T,(shape[1],shape[0]),flags=cv2.INTER_AREA).astype(np.float32)/255 for n in ('my','his')]
def draw(Pt,U,V,ok,C,R,f,tex,W=1920,H=1080,jump=1.5,tw=1920,th=1080):
    """points grid -> picture, inverse distance, source positions"""
    k=W/1920; fx,px,py=lens(f); p=((Pt-C.astype(np.float32))@R.T.astype(np.float32)).astype(np.float32); z=p[...,2]; zz=np.where(z>.03,z,1.); X=np.where(z>.03,px*k+fx*k*p[...,0]/zz,-1e5).astype(np.float32); Y=np.where(z>.03,py*k+fx*k*RY*p[...,1]/zz,-1e5).astype(np.float32)
    zb=np.zeros((H,W),np.float32); ub=np.full((H,W),-9.,np.float32); vb=np.full((H,W),-9.,np.float32); raster(X,Y,z,U,V,ok&(z>.03),W,H,zb,ub,vb,jump); im=cv2.remap(tex,ub*tex.shape[1]/tw,vb*tex.shape[0]/th,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); return im,zb,ub,vb
def hismask(k,n='his'):
    M=np.load(f'projects/bad05/trk/p2/m/b_{k:05d}.npz')[n]; return cv2.resize(M,(1920,1080),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
def mycar(W,C,R,f,K=(1190,1185,1197,1199),at=460,w=1920,h=1080):
    from seg import film
    I=None; hb=hudb(6)
    for k in K:
        Pt,U,V,z=points(W,k); my,his=masks(k); d=P(W,at)-P(W,k-715)-off(k)+(fix(W) if at<=461 else off(at+715)); med=np.median(z[my>.9]); ok=(my>.35)&(z>med*.72)&(z<med*1.5); im,zb,ub,vb=draw(Pt+d.astype(np.float32),U,V,ok,C,R,f,film('b',k),w,h); a=cv2.remap((1-hb).astype(np.float32)*hismask(k,'my'),ub,vb,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*(zb>0)
        if I is None: I,A=im*a[...,None],a
        else: I=I+im*(a*(1-A))[...,None]; A=A+a*(1-A)
    return I/np.maximum(A,1e-3)[...,None],A
if __name__=='__main__':
    W=Duel('p2'); C,R,f=W.cam('a',460); I,A=mycar(W,C,R,1004.); I[A<.3]=(160,0,160); cv2.imwrite('projects/bad05/tmp/bcar.jpg',np.clip(I,0,255).astype(np.uint8),[1,90])
