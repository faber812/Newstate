"""Open shutter over real recorded frames: the picture between source positions a and b, every frame drawn out along its own motion."""
import cv2,numpy as np
DIS=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); gx,gy=np.meshgrid(np.arange(1920,dtype=np.float32),np.arange(1080,dtype=np.float32))
_f={}
def flow(k,get):
    """motion of the picture from source frame k to k+1, full size; get(k) = sRGB frame without buttons"""
    if k not in _f:
        if len(_f)>12: _f.pop(next(iter(_f)))
        g=lambda q:cv2.cvtColor(cv2.resize(get(q).clip(0,255).astype(np.uint8),(960,540),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY); f=DIS.calc(g(k),g(k+1),None); f=np.dstack([cv2.medianBlur(f[...,i].copy(),5) for i in (0,1)]); _f[k]=cv2.resize(cv2.GaussianBlur(f,(0,0),1.5),(1920,1080),interpolation=cv2.INTER_LINEAR)*2
    return _f[k]
def smear(a,b,lin,get,px=5.,most=26):
    """mean of the light between positions a and b. lin(k) = linear picture of source frame k"""
    a,b=float(a),float(b); m=(a+b)/2; f=flow(int(np.floor(m)),get); d=np.percentile(np.hypot(f[...,0],f[...,1]),92)*(b-a); n=int(np.clip(np.ceil(d/px),3,most)); o=0.
    for j in range(n):
        t=a+(j+.5)/n*(b-a); k=int(np.floor(t)); u=t-k; f=flow(k,get)
        if u<=.5: p=lin(k); q=cv2.remap(p,gx-f[...,0]*u,gy-f[...,1]*u,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) if u>.02 else p
        else: q=cv2.remap(lin(k+1),gx+f[...,0]*(1-u),gy+f[...,1]*(1-u),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        o=o+q
    return o/n
