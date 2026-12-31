"""The film's clock. n = beat of the song, F = frame of the film (60/s). F=(n-10)*40 up to n110, at F4000 the song jumps to n128: F=(n-28)*40."""
import numpy as np
END=4640
KILL={'k1':(378,560),'k2':(714,880),'k3':(1195,1320),'k4':(1541,1640),'k5':(1875,1960),'k6':(2170,2280),'k7':(2466,2600),'k8':(3405,3080),'k9':(3732,3560),'k10':(4028,3880)}  # source frame, film frame
# scene: first film frame, end, keys (film frame, source frame). Speed is 1 up to every kill, slow after it, fast only on a join
SC=dict(
 s1=(182,682,[(182,0),(560,378),(574,382.2),(640,402),(682,424)]),
 s2=(682,1002,[(682,520),(694,528),(880,714),(894,718),(970,736),(986,742),(1002,781)]),
 s3=(1002,1403,[(1002,850),(1012,887),(1320,1195),(1332,1198.6),(1380,1218),(1390,1233),(1403,1278)]),
 s4=(1403,1763,[(1403,1304),(1640,1541),(1654,1545.2),(1736,1571),(1748,1579),(1763,1602)]),
 s5=(1763,2130,[(1763,1664),(1770,1685),(1960,1875),(1974,1880),(1992,1893),(2050,1922),(2100,1944),(2130,1957)]),
 s6=(2130,2780,[(2130,2046),(2156,2046),(2280,2170),(2294,2174.2),(2340,2191),(2366,2222),(2396,2262),(2600,2466),(2612,2469.6),(2640,2482),(2704,2552),(2752,2598),(2780,2689)]),
 s8=(2780,3312,[(2780,3095),(2787,3112),(3080,3405),(3094,3409.2),(3180,3436),(3250,3478),(3280,3494),(3312,3519)]),
 s9=(3312,4040,[(3312,3525),(3394,3566),(3560,3732),(3574,3736.2),(3626,3753),(3648,3772),(3664,3812),(3880,4028),(3894,4032),(3960,4053),(4000,4066),(4040,4074)]))
EVE=dict(k1=(560,682),k2=(880,1002),k3=(1320,1403),k4=(1640,1763),k5=(1960,2130),k6=(2280,2372),k7=(2600,2748),k8=(3080,3312),k9=(3560,3646),k10=(3880,4040))   # film frames that are lit anew
def curve(keys,n):
    """monotone cubic through the keys; stretches of speed 1 stay exactly 1"""
    k=np.array(keys,float); x,y=k[:,0],k[:,1]; h=np.diff(x); d=np.diff(y)/h; m=np.zeros(len(x)); m[0],m[-1]=d[0],d[-1]
    for i in range(1,len(x)-1): a,b=d[i-1],d[i]; m[i]=1. if min(abs(a-1),abs(b-1))<1e-6 else 0 if a*b<=0 else 2*a*b/(a+b)
    q=np.arange(n)+x[0]; i=np.clip(np.searchsorted(x,q,'right')-1,0,len(h)-1); u=(q-x[i])/h[i]; o=y[i]*(1+2*u)*(1-u)**2+h[i]*m[i]*u*(1-u)**2+y[i+1]*u*u*(3-2*u)+h[i]*m[i+1]*u*u*(u-1); r=np.round(o); return np.where(np.abs(o-r)<2e-3,r,o)
C={n:curve(k,b-a+1) if n!='s6' else np.r_[np.full(26,2046.),curve(k[1:],b-2156+1)] for n,(a,b,k) in SC.items()}      # s6 stands still for 26 frames while the camera is still in the glass
_s3,_s9=C['s3'].copy(),C['s9'].copy()                       # after two kills the slow piece runs twice as fast at first (every second of the pictures there are), then stands almost still: caption and feed need time to be read
def _tail(keys,m0):
    k=np.array(keys,float); x,y=k[:,0],k[:,1]; h=np.diff(x); d=np.diff(y)/h; m=np.zeros(len(x)); m[0],m[-1]=m0,d[-1]
    for i in range(1,len(x)-1): m[i]=2*d[i-1]*d[i]/(d[i-1]+d[i])
    q=np.arange(x[0],x[-1]+1); i=np.clip(np.searchsorted(x,q,'right')-1,0,len(h)-1); u=(q-x[i])/h[i]; return y[i]*(1+2*u)*(1-u)**2+h[i]*m[i]*u*(1-u)**2+y[i+1]*u*u*(3-2*u)+h[i]*m[i+1]*u*u*(u-1)
def _twice(old,a,F1,F2,keys):
    """old curve that starts at film frame a: from F1 to F2 every second picture, then through the keys"""
    o=old.copy(); n=F2-F1; o[F1-a:F2-a+1]=old[F1-a:F1-a+2*n+1:2]; k=[(F2,float(o[F2-a]))]+keys; t=_tail(k,float(o[F2-a]-o[F2-a-1])); o[F2-a:F2-a+len(t)]=t; return o
C['s3']=_twice(_s3,1002,1332,1356,[(1368,1226.),(1391,1233.),(1403,1278.)]); C['s9']=_twice(_s9,3312,3894,3934,[(3944,4060.9),(4000,float(_s9[4000-3312]))])
def scene(F): return next((n for n,(a,b,_) in SC.items() if a<=F<b),None)
def src(n,F): a,b,_=SC[n]; c=C[n]; i=float(np.clip(F-a,0,len(c)-1)); j=int(i); return float(c[j]+(c[min(j+1,len(c)-1)]-c[j])*(i-j))
def speed(n,F): return src(n,F+.5)-src(n,F-.5) if SC[n][0]<F<SC[n][1]-1 else src(n,F+1)-src(n,F) if F<=SC[n][0] else src(n,F)-src(n,F-1)
def kill(F): return next((k for k,(a,b) in EVE.items() if a<=F<b),None)
if __name__=='__main__':
    for n,(a,b,k) in SC.items():
        c=C[n]; v=np.diff(c); assert (v>=-1e-6).all(),n; print(n,a,b,'source %.0f..%.0f'%(c[0],c[-1]),'speed %.2f..%.2f'%(v.min(),v.max()),'whole',int((np.abs(v-1)<1e-6).sum()),'slow',int((v<.99).sum()),'fast',int((v>1.01).sum()))
    for k,(s,F) in KILL.items(): print(k,'beat',F/40+10,src(scene(F),F)==s,end='; ')
    m=[(F,round(src(scene(F),F),2)) for k,(a,b) in EVE.items() for F in range(a,b)]; print('\nlit frames',len(m),'in between',sum(abs(s-round(s))>.04 for _,s in m))
