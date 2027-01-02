"""exact speed and place of the slowed start inside the full song"""
import sys; sys.path[:0]=['.']
import numpy as np
from scipy.signal import butter,sosfiltfilt,fftconvolve
from studio.video import sound
SR=11025; a=sound('projects/edit04/song/a_start.mp3',SR).mean(0); b=sound('projects/edit04/song/b_rest.m4a',SR).mean(0)
so=butter(4,[90,3200],'bandpass',fs=SR,output='sos'); a=sosfiltfilt(so,a); b=sosfiltfilt(so,b)
def xc(seg,lo,hi):                       # normalised correlation of seg in b[lo:hi]
    B=b[int(lo*SR):int(hi*SR)]; c=fftconvolve(B,seg[::-1],'valid'); e=np.sqrt(np.maximum(fftconvolve(B**2,np.ones(len(seg)),'valid'),1e-9)); c=c/e/np.linalg.norm(seg); k=int(np.abs(c).argmax()); return c[k],lo+k/SR
def rs(x,r): n=int(len(x)*r); return np.interp(np.arange(n)/r,np.arange(len(x)),x)
best=[]
for r in np.arange(.860,.886,.0005):
    s=rs(a[int(4*SR):int(7*SR)],r); v,t=xc(s,130,150); best.append((abs(v),r,t))
best.sort(reverse=True); print(best[:5])
# the same speed checked at several places of the start: one constant factor means one recording slowed like a tape
r0=best[0][1]; out=[]
for t0 in (0.3,2.,5.,8.,11.,14.,17.):
    w=2.6; B=[]
    for r in np.arange(r0-.0016,r0+.0017,.0002):
        v,t=xc(rs(a[int(t0*SR):int((t0+w)*SR)],r),134+t0*.87-2.5,134+t0*.87+10); B.append((abs(v),v,r,t))
    B.sort(reverse=True); out.append((t0,B[0])); print('start %.1f s: match %.2f at speed %.4f, place in the song %.3f'%(t0,B[0][1],B[0][2],B[0][3]))
X=np.array([(t,b[3]) for t,b in out if b[0]>.15]); p=np.polyfit(X[:,0],X[:,1],1); print('line: song = %.3f + %.5f * start'%(p[1],p[0]),'errors ms',np.round((np.polyval(p,X[:,0])-X[:,1])*1000,1))
