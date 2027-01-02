"""The red-zone banner out of frames 168-207: sky and far trees from frame 210, laid over by alignment of what is seen round the banner.  clean(k, picture) -> picture"""
import sys,os,cv2,numpy as np,json; sys.path[:0]=['projects/bad05','.']
J='/home/user/Newstate/projects/bad05/trk/p0/ban.json'; BX=(728,66,1196,270); _m=None; _s=None
def src():
    global _s
    if _s is None:
        from sheet import rd
        for i,f in rd(210,211,1,1920,1080): _s=f.astype(np.float32).copy()
        _s[:100]=_s[100:104].mean(0)[None]; a=_s[92:136,1150:1350]; w=np.linspace(0,1,200)[None,:,None]; a[:]=(_s[92:136,1140:1150].mean(1)[:,None]*(1-w)+_s[92:136,1350:1362].mean(1)[:,None]*w)          # its own compass and label become sky
    return _s
def solve():
    from sheet import rd
    s=cv2.GaussianBlur(cv2.cvtColor(src().astype(np.uint8),cv2.COLOR_BGR2GRAY),(0,0),1.5).astype(np.float32); O={}; X0,Y0,X1,Y1=470,128,1560,345; M=np.eye(2,3,dtype=np.float32); M[0,2]=0
    F={i:f.copy() for i,f in rd(168,211,1,1920,1080)}
    for k in range(209,167,-1):          # source crop is the template, the picture with the banner the input with its mask
        g=cv2.GaussianBlur(cv2.cvtColor(F[k],cv2.COLOR_BGR2GRAY),(0,0),1.5).astype(np.float32); m=np.zeros((1080,1920),np.uint8); m[Y0-20:Y1+20,X0-120:X1+120]=255
        for x0,y0,x1,y1 in ((BX[0]-6,0,BX[2]+6,BX[3]+4),(560,262,680,368),(1150,300,1262,436)): m[y0:y1,x0:x1]=0
        if k==209: M=np.float32([[1,0,X0],[0,1,Y0]]); r=1.
        else: r,M=cv2.findTransformECC(s[Y0:Y1,X0:X1],g,M,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-5),m,1)
        O[k]=dict(M=M.tolist(),o=[X0,Y0],r=float(r))
    json.dump(O,open(J,'w')); print([(k,round(O[k]['r'],3),[round(v,2) for v in np.array(O[k]['M'])[:,2]-[X0,Y0]]) for k in (209,204,198,192,186,180,174,168)])
def clean(k,f):
    global _m
    if _m is None: _m=json.load(open(J))
    q=_m[str(k)]; M=np.array(q['M']); X0,Y0=q['o']; A=np.eye(3); A[:2]=M; A=A@np.array([[1,0,-X0],[0,1,-Y0],[0,0,1]]); w=cv2.warpPerspective(src(),A,(1920,1080),flags=cv2.INTER_LINEAR); x0,y0,x1,y1=BX; f=f.astype(np.float32)
    m=np.zeros((1080,1920),np.float32); m[70:190,800:1130]=1; m[168:264,734:1184]=1; ring=cv2.dilate(m,np.ones((45,45),np.uint8)); ring[:74]=0; ring[88:134,1160:1360]=0; ring*=1-cv2.dilate(m,np.ones((9,9),np.uint8)); d=(f-w); b=lambda a:cv2.GaussianBlur(a,(0,0),34); low=b(np.clip(d,-25,25)*ring[...,None])/np.maximum(b(ring),1e-3)[...,None]; m=cv2.GaussianBlur(m,(0,0),4)[...,None]; m[:70]=0; o=f*(1-m)+(w+low)*m
    g=np.zeros((74,1920),np.float32); g[20:74,850:1075]=1; g=cv2.GaussianBlur(g,(0,0),14,borderType=cv2.BORDER_REPLICATE)*np.clip((np.arange(74)[:,None]-20)/22,0,1); t=o[:74].copy(); gr=(t[...,0]*.5+t[...,1]*.5)*.97; red=np.maximum(t[...,2]-gr,0)*g; t[...,2]-=red; t[...,:2]+=red[...,None]*.35; o[:74]=t; return o
if __name__=='__main__':
    from sheet import rd
    solve(); O=[]
    for i,f in rd(168,208,8,1920,1080): a=f[40:340,600:1320]; b=clean(i,f)[40:340,600:1320].astype(np.uint8); O.append(np.hstack([a,b]))
    cv2.imwrite('projects/bad05/tmp/ban.jpg',np.vstack(O),[1,92])
