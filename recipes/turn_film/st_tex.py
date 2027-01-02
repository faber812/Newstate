"""Clean pictures for the stopped time scene.  python st_tex.py -> cl/st_tex.npz, tmp/stx.jpg
A = frame 686 (objects only), B = frame 648 made wider (400 cells to the right, 175 up, 4 px of 4K each), gate, fire, gun, fences"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wallgeo import live4k
from st_ground import dz4,cam,hud,height,ZS,RY
W4,H4=3840,2160; PT,PR=700,1600
def poly(shape,P,v=1): m=np.zeros(shape,np.uint8); [cv2.fillPoly(m,[np.int32(p)],v) for p in P]; return m
def fillv(v,bad,n=7):
    """smooth numbers into the holes, from coarse to fine"""
    o=v.copy(); w=(~bad).astype(np.float32); out=None
    for k in range(n,-1,-1):
        s=2**k; h_,w_=max(1,v.shape[0]//s),max(1,v.shape[1]//s); a=cv2.resize(v*w,(w_,h_),interpolation=cv2.INTER_AREA); b=cv2.resize(w,(w_,h_),interpolation=cv2.INTER_AREA); up=None if out is None else cv2.resize(out,(w_,h_),interpolation=cv2.INTER_LINEAR); r=a/np.maximum(b,1e-6); t=np.clip(b*3,0,1); out=r if up is None else r*t+up*(1-t)
    return np.where(bad,out,o)
def heal(im,bad,s=2,r=7):
    """picture filled under a mask (half size is enough for what stands far away)"""
    a=cv2.resize(im,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA); b=cv2.dilate(cv2.resize(bad.astype(np.uint8),(a.shape[1],a.shape[0]),interpolation=cv2.INTER_NEAREST),np.ones((3,3),np.uint8)); q=cv2.resize(cv2.inpaint(a,b,r,cv2.INPAINT_TELEA),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_CUBIC); m=cv2.GaussianBlur(bad.astype(np.float32),(0,0),1.5)[...,None]; m=np.maximum(m,bad[...,None]); return np.clip(im*(1-m)+q*m,0,255).astype(np.uint8)
# the gate in frame 648 (4K pixels)
G_L=[[(2408,868),(2498,600),(2540,455),(2556,420),(2580,408),(2600,412),(2574,440),(2526,600),(2438,870)],[(2452,893),(2525,600),(2566,452),(2584,420),(2606,408),(2624,432),(2596,452),(2553,600),(2483,892)],[(2512,552),(2545,552),(2545,566),(2508,566)],[(2382,866),(2404,858),(2492,892),(2490,901),(2455,901)]]
G_B=[[(2590,410),(2740,408),(2740,434),(2590,436)],[(2574,486),(2780,486),(2780,503),(2570,503)],[(2609,432),(2622,432),(2622,490),(2609,490)],[(2636,404),(2660,404),(2656,490),(2636,490)],[(2702,442),(2738,404),(2866,402),(2882,414),(3040,414),(3056,402),(3152,404),(3162,420),(3152,452),(3100,512),(2752,514)],[(2712,384),(2770,376),(2842,378),(2842,402),(2710,402)],[(3008,384),(3070,378),(3142,380),(3142,404),(3008,402)]]
G_R=[[(3148,412),(3282,412),(3296,420),(3280,436),(3148,436)],[(3112,486),(3280,486),(3284,500),(3112,502)],[(3224,412),(3250,412),(3260,846),(3236,846)],[(3262,414),(3290,418),(3312,500),(3326,600),(3366,866),(3336,866),(3300,600),(3290,500)]]
if __name__=='__main__':
    T=hud(); T4=cv2.resize(T,(W4,H4),interpolation=cv2.INTER_LINEAR); Z={}
    # ---- B
    f=live4k(648); b,_=dz4(f); C,R,F,v=cam(648); hz,_=height(648); gate=cv2.dilate(poly((H4,W4),G_L+G_B+G_R),np.ones((9,9),np.uint8))>0
    hb=(T4<.95); hb[:170,1180:2760]|=True; hb[:130,180:960]=True; hb[200:400,2500:2760]|=False; hb=cv2.dilate(hb.astype(np.uint8),np.ones((13,13),np.uint8))>0
    tag=poly((H4,W4),[[(1590,360),(1850,360),(1850,540),(1590,540)]])>0          # the other man's name over the yellow house
    bad=hb|gate|tag; bad[1120:]=False; B=heal(b,bad); purple=np.clip((B[...,0].astype(np.float32)-np.maximum(B[...,1],B[...,2]*1.)-26)/60,0,1); x=np.clip((np.arange(W4)-2900)/600,0,1)*1.; k=(purple*np.maximum(x[None],np.clip((420-np.arange(W4))/420,0,1)[None]))[...,None]; gr=B.astype(np.float32); m=gr.mean(2,keepdims=True); B=np.clip(gr*(1-k)+(m*np.float32([1.12,1.0,.93]))*k,0,255).astype(np.uint8)
    vb=cv2.resize(v,(960,540),interpolation=cv2.INTER_NEAREST).astype(np.float32); bq=cv2.resize((gate|hb|tag).astype(np.uint8),(960,540),interpolation=cv2.INTER_NEAREST)>0; bq=cv2.dilate(bq.astype(np.uint8),np.ones((5,5),np.uint8))>0; bq[280:]=False; vb=fillv(vb,bq); uu,tt=np.meshgrid((np.arange(960)*2+.5-960)/F,(np.arange(540)*2+.5-540)/(F*RY)); hz=C[2]+(uu*R[0,2]+tt*R[1,2]+R[2,2])/vb-ZS; ob=(hz>.28)|(vb<1/80.); ob[255:]=False; ob[:,:][cv2.resize(poly((H4,W4),[[(1150,960),(2320,960),(2320,1240),(1150,1240)]]),(960,540),interpolation=cv2.INTER_NEAREST)>0]=False
    CUT=3300; B=B[:,:CUT]; vb=vb[:,:CUT//4]; ob=ob[:,:CUT//4]; PR=W4+1600-CUT
    B=cv2.copyMakeBorder(B,PT,0,0,PR,cv2.BORDER_REFLECT_101)[:PT+1100]; VB=np.pad(vb,((PT//4,0),(0,PR//4)),mode='reflect')[:PT//4+275]; OB=np.pad(ob,((PT//4,0),(0,PR//4)),mode='reflect')[:PT//4+275]; Z.update(B=B,VB=VB,OB=OB)
    # ---- A
    f=live4k(686); a,_=dz4(f); C,R,F,v=cam(686); hz,_=height(686); va=v.astype(np.float32)
    bad=(T4<.95); bad[:150,1180:2760]=True; bad[:130,180:960]=True; bad[200:360,780:1020]=True; bad[880:1180,240:1290]=True; bad[1280:1520,1240:2600]=True; bad=cv2.dilate(bad.astype(np.uint8),np.ones((13,13),np.uint8))>0
    gate6=poly((H4,W4),[[(2000,840),(2170,150),(2210,100),(2290,100),(2150,870),(2030,870)],[(2190,95),(2420,40),(3130,40),(3130,262),(2500,262),(2200,255)]])>0; fire6=poly((H4,W4),[[(2570,262),(2570,830),(3720,830),(3720,0),(2640,0)]])>0; gun6=poly((H4,W4),[[(1600,720),(2260,720),(2260,1260),(2400,1300),(2400,2160),(1440,2160),(1440,1640),(1580,1640)]])>0; fence=poly((H4,W4),[[(0,1160),(1230,1010),(1620,990),(1620,1330),(0,1560)]])>0
    near=(hz>.28)&(va>1/11.); ok=((hz>.28)|(va<1/80.)); q=lambda m:cv2.resize(m.astype(np.uint8),(960,540),interpolation=cv2.INTER_AREA)>0
    hole=q(bad); ok&=~q(gate6)&~q(fire6)&~q(gun6)&~q(fence)&~hole; led=q(poly((H4,W4),[[(2390,1830),(3110,1370),(3840,1215),(3840,2160),(2390,2160)]])); ok|=led; A=a.copy(); lb=bad.copy(); lb[1950:2140,3260:3660]=True; lb[1480:1780,3380:3620]=True; lb[:1160]=False; lb[:,:2300]=False; lb[1900:2090,2640:2990]=True; lb[1640:2160,3390:3840]|=(a[1640:2160,3390:3840].max(2)<200)&(a[1640:2160,3390:3840,2]>a[1640:2160,3390:3840,1]*.95); A=heal(A,lb,4,9)
    fr=poly((H4,W4),[[(2380,1926),(3140,1744),(2790,2165),(2380,2165)]])>0; lm=(cv2.dilate(lb.astype(np.uint8),np.ones((41,41),np.uint8))>0)&fr; kn=(fr&~lm&(A.max(2)<190)).astype(np.float32)[::4,::4]; a4=A[::4,::4].astype(np.float32); lo=cv2.GaussianBlur(a4*kn[...,None],(0,0),28)/np.maximum(cv2.GaussianBlur(kn,(0,0),28),1e-3)[...,None]; lo=cv2.resize(lo,(W4,H4),interpolation=cv2.INTER_CUBIC); m_=cv2.GaussianBlur(lm.astype(np.float32),(0,0),9)[...,None]*fr[...,None]; A=np.clip(A*(1-m_)+lo*m_,0,255).astype(np.uint8)
    # the ledge ends behind the gun: its end is drawn on along the ledge, as a slanted edge
    L,K=330,70; yy,xx=np.mgrid[0:H4,0:W4]; new=(xx<2400)&(xx>2470-(yy-1730)*.80)&(yy>1727+(2470-xx)*.2116); sh=np.roll(np.roll(A,-L,1),K,0); A[new]=sh[new]; l4,k4=L/4,K/4; my,mx=np.mgrid[0:va.shape[0],0:va.shape[1]].astype(np.float32); v1=cv2.remap(va.astype(np.float32),mx+l4,my-k4,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); v2=cv2.remap(va.astype(np.float32),mx+2*l4,my-2*k4,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); n4=new[2::4,2::4]; va=va.copy(); va[n4]=(2*v1-v2)[n4]; ok|=n4; yq,xq=np.mgrid[0:ok.shape[0],0:ok.shape[1]]*4+2; ok&=~((xq<2470-(yq-1730)*.80)&(xq>1500)&(yq>1560))
    Z.update(A=A,VA=va,OA=ok)
    o=[cv2.resize(B,(1360,450),interpolation=cv2.INTER_AREA)]; t=cv2.resize(B,(OB.shape[1],OB.shape[0]),interpolation=cv2.INTER_AREA); t[~OB]=(90,0,90); o.append(cv2.resize(t,(1360,450))); u=cv2.resize(A,(960,540),interpolation=cv2.INTER_AREA); u[~ok]=(90,0,90); u=cv2.copyMakeBorder(u,0,0,0,400,cv2.BORDER_CONSTANT); o.append(u); cv2.imwrite('projects/edit04/tmp/stx.jpg',np.vstack(o),[1,88])
    np.savez('projects/edit04/cl/st_tex.npz',**Z); print({k:x.shape for k,x in Z.items()})
