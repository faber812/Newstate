"""Where the camera looks at every source frame: heading from the game's compass (12 readings a second) with the skyline's own motion in between, pitch from the skyline. -> t/cam.npz yaw, pit (radians)"""
import sys; sys.path[:0]=['projects/ny27/at']; import numpy as np; from scipy.ndimage import gaussian_filter1d as G
P='projects/ny27/at/t/'; c=np.load(P+'compass.npz'); T=np.load(P+'trk.npy'); N=4163; LAG=1.
CUT=[58,825,1303,1663,2045,3525,4162]                       # first frame of every take of the recording
h=np.full(N,np.nan); h[c['k']]=c['h']; s=np.zeros(N); s[c['k']]=c['s']; sy=np.r_[-T[:,1]/990.,[0]*(N-len(T))]; sp=np.r_[T[:,2]/1210.,[0]*(N-len(T))]
for a in (222,652,860,1306,1714,3526):
    for k,y,p,n,g in np.load(P+f'skytrk_{a}.npz')['d']:
        if y==y and g>.3 and n>1500: sy[int(k)],sp[int(k)]=y,p
yaw,pit=np.zeros(N),np.zeros(N); w0=0.
for a,b in zip(CUT,CUT[1:]):
    k=np.arange(a,b); H=np.degrees(np.unwrap(np.radians(np.interp(k,k[np.isfinite(h[a:b])],h[a:b][np.isfinite(h[a:b])])))) if not np.isfinite(h[a:b]).all() else np.degrees(np.unwrap(np.radians(h[a:b]))); f=np.degrees(np.r_[0,np.cumsum(sy[a:b-1])]); u=np.r_[[i for i in range(1,len(k)) if abs(H[i]-H[i-1])>.05 and s[k[i]]>.55]]
    # hold: where the reading does not change for long the camera stands
    u=np.unique(np.r_[u,[i for i in range(22,len(k)) if (np.abs(H[i-22:i+1]-H[i])<.05).all()]]).astype(int); x=u-LAG; r=H[u]-np.interp(x,np.arange(len(k)),f); raw=np.interp(np.arange(len(k)),x,r); lo=G(raw,7.); w=np.clip(np.abs(raw-lo)/.7,0,1); w=G(np.maximum.reduce([np.roll(w,j) for j in range(-3,4)]),2.); yaw[a:b]=np.radians(f+lo*(1-w)+raw*w); pit[a:b]=np.r_[0,np.cumsum(sp[a:b-1])]
    print(a,b,'readings',len(u),'correction %.1f..%.1f degrees'%(r.min(),r.max()),'largest steps',[(int(a+i),round(float(np.diff(np.degrees(yaw[a:b]))[i]),1)) for i in np.argsort(-np.abs(np.diff(yaw[a:b])))[:5]])
flat=pit.copy()
for a,b in zip(CUT,CUT[1:]): flat[a:b]=pit[a:b]-G(pit[a:b],45.)
np.savez(P+'cam.npz',yaw=yaw,pit=pit,flat=flat)
