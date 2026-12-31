"""areas of a finished lit scene that change their light from one frame to the next although the picture under them only moves.  python flick2.py k1 k2 ... [sheet.jpg]"""
import sys,os; sys.path[:0]=['projects/ny27','.']; import cv2,numpy as np; from tl import *
T='projects/ny27/tmp/'; w,h=320,180; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); O=[]; sheet=[a for a in sys.argv[1:] if a.endswith('.jpg')]
hud=np.ones((h,w),np.float32); hud[70:122,18:135]=0; hud[106:146,88:230]=0; hud[134:170,120:150]=0; hud[:22,95:225]=0
for k in [a for a in sys.argv[1:] if not a.endswith('.jpg')]:
    a,b=EVE[k]; D=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); p=None; R=[]; M={}
    for F in range(a,b):
        f=cv2.imread(f'{T}lit/{F:05d}.png',cv2.IMREAD_REDUCED_COLOR_4)
        if f is None: p=None; continue
        f=cv2.resize(f,(w,h),interpolation=cv2.INTER_AREA); f=cv2.medianBlur(f,3); g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
        if p is not None:
            v=D.calc(g,p[1],None); q=cv2.remap(p[0],gx+v[...,0],gy+v[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); d=cv2.GaussianBlur(f.astype(np.float32)-q,(0,0),2.5); e=np.abs(d).max(-1)*hud; e[:4]=0; e[-4:]=0; e[:,:4]=0; e[:,-4:]=0; R.append((F,float((e>7).mean()*100),float(np.percentile(e,99.5)))); M[F]=(e,f)
        p=(f,g)
    s=np.array([r[1] for r in R]); med=np.array([np.median(s[max(0,i-6):i+7]) for i in range(len(s))]); o=[(R[i][0],round(s[i],1),round(R[i][2])) for i in range(len(s)) if s[i]>max(3*med[i],1.2) and R[i][0]>a+34]; print(k,'typical %.2f%%'%np.median(s[34:]),'jumps',o[:40],flush=True)
    for F,x,y in sorted(o,key=lambda t:-t[1])[:4]:
        e,f=M[F]; v=f.astype(np.float32)*.6; v[...,2]+=np.minimum(e*9,200); v=cv2.resize(v.clip(0,255).astype(np.uint8),(640,360)); cv2.putText(v,f'{k} F{F} {x}%',(8,24),0,.7,(0,255,255),2); O.append(v)
if sheet and O:
    while len(O)%4: O.append(O[0]*0)
    cv2.imwrite(sheet[0],np.vstack([np.hstack(O[i:i+4]) for i in range(0,len(O),4)]),[1,86])
