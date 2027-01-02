"""Cleans the round background: no mirrored half, no healed strips; the burning crate's smoke goes on upward.  st_pano.build() first, then this -> cl/st_pano.npz"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from st_pano import RES,RY,YA,YB,PA,PB,NW,NH,build
ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def noise(r,h,w,s,a):
    o=np.zeros((h,w),np.float32)
    for k,g in zip(s,a): o+=g*cv2.resize(cv2.GaussianBlur(r.normal(0,1,(h//k+5,w//k+5)).astype(np.float32),(0,0),1.)*3.2,(w,h),interpolation=cv2.INTER_CUBIC)
    return o
def clean():
    q=dict(np.load('projects/edit04/cl/st_pano.npz')); P=q['P'].astype(np.float32); d=180/np.pi; y=(YA+(np.arange(NW)+.5)/RES)*d; p=(PB-(np.arange(NH)+.5)/(RES*RY))*d; T,Q=np.meshgrid(y.astype(np.float32),p.astype(np.float32))
    col=lambda s:((s/d-YA)*RES-.5).astype(np.float32); row=lambda a:((PB-a/d)*(RES*RY)-.5).astype(np.float32)
    # the sky alone: every column from well above the trees, down to the horizon
    r=np.random.default_rng(3); sky=cv2.GaussianBlur(P,(0,0),30); k0=int(row(np.float32(10.))); base=sky[k0]; base=cv2.GaussianBlur(base[None],(0,0),220,borderType=cv2.BORDER_REFLECT)[0]; lowc=np.float32([138,112,92]); S_=np.where((Q>10)[...,None],P,base[None]*(1-ss(10,-2,Q)[...,None])+lowc*ss(10,-2,Q)[...,None])
    # right of the crate: real houses and trees, nearer (1.6x), then the same street turned round
    K=.625; sA=9.3-(43-T)*K; pA=-1+(Q+1)*K; A=cv2.remap(P,col(sA),row(pA),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); B=cv2.remap(P,col(52.3-T),row(Q),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    hi=ss(5.2,7.5,Q)[...,None]; A=A*(1-hi)+S_*hi if False else A; w=ss(42.2,43.8,T)[...,None]; N=A*(1-w)+B*w; w=ss(22.2,24.0,T)[...,None]; O=P*(1-w)+N*w; bl=np.clip((O[...,0]-np.maximum(O[...,1],O[...,2])-4)/12,0,1); sm=(cv2.erode(bl,np.ones((7,7)))>.95)&(Q>.8); wt=sm.astype(np.float32); D=cv2.GaussianBlur((S_-O)*wt[...,None],(0,0),55)/np.maximum(cv2.GaussianBlur(wt,(0,0),55),1e-3)[...,None]; bl=cv2.GaussianBlur(cv2.erode(bl,np.ones((3,3))),(0,0),1.6)*ss(.6,1.6,Q)*ss(-22.,7.,T)*(cv2.GaussianBlur(wt,(0,0),55)>.02); O=O+D*bl[...,None]
    # over the crate: the healed gate goes, sky comes back beside the smoke
    n1=noise(r,NH,NW,(260,120,54,24,11),(1.,.6,.36,.22,.13)); n2=noise(r,NH,NW,(300,140,60),(1.,.55,.3))
    g=ss(10.2,11.4,T)*(1-ss(22.5,24.,T))*ss(2.4,4.4,Q+.35*n1); O=O*(1-g[...,None])+S_*g[...,None]
    c=17.2+.30*np.maximum(Q-3,0)+.55*n2*ss(-2,9,Q); hw=5.6+.26*np.maximum(Q-2,0)+.25*np.maximum(-Q,0)+1.9*(1-ss(-.5,3.5,Q))*(T<c); e=np.abs(T-c)/hw+.17*n1; den=(1-ss(.62,1.06,e))*(1-ss(7.,27.,Q+2.2*n2+1.4*n1)); core=np.clip(.80+.20*n1,0,1); den=np.clip(den*core,0,.97)
    # inside the recorded smoke keep the recorded detail
    keep=(1-ss(.35,.8,np.abs(T-17.6)/5.2))*(1-ss(1.5,4.5,Q)); den=den*(1-.75*keep)
    lit=np.clip(.5+.5*noise(r,NH,NW,(200,90,40,18),(.7,.5,.34,.2)),0,1); smoke=np.float32([46,36,38])*(1-lit[...,None])+np.float32([104,82,74])*lit[...,None]*(.45+.55*ss(0,22,Q))[...,None]+np.float32([10,26,58])*(1-ss(-6,3,Q))[...,None]; O=O*(1-den[...,None])+smoke*den[...,None]
    P2=np.clip(O,0,255).astype(np.uint8); q['P']=P2; np.savez('projects/edit04/cl/st_pano.npz',**q); t=cv2.resize(P2,(2260,1443),interpolation=cv2.INTER_AREA)[250:1000,900:2260]; cv2.imwrite('projects/edit04/tmp/pano.jpg',t,[1,92])
if __name__=='__main__': build(); clean()
