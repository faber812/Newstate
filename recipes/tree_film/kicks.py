# where the kicks really are, and the tempo they give
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt,find_peaks
x,sr=sf.read('projects/ny27/tmp/s22.wav'); 
def env(a,b,h=110):
    y=sosfiltfilt(butter(4,(a,b),'band',fs=sr,output='sos'),x); y=y[:len(y)//h*h].reshape(-1,h); return np.sqrt((y**2).mean(1)),h/sr
def ons(a,b,th,gap):
    e,d=env(a,b); l=20*np.log10(e+1e-5); k=int(.03/d); r=np.zeros_like(l); r[k:]=np.maximum(l[k:]-l[:-k],0); r[l<l.max()-22]=0; p,_=find_peaks(r,height=th,distance=int(gap/d)); return p*d-.015,r[p]
# the kick starts with a click: mid-low band 110-260 together with the sub
t,s=ons(140,420,7,.12); 
def fit(t,lo,hi,a,b):
    t=t[(t>a)&(t<b)]; best=[]
    for T in np.arange(lo,hi,.0002):
        z=np.exp(2j*np.pi*t/T).mean(); best.append((abs(z),T,(np.angle(z)/(2*np.pi)*T)%T))
    return sorted(best,reverse=True)[0],len(t)
for a,b in ((21,41),(42.5,62),(89,107),(11,20)):
    print((a,b),[ (n,)+tuple(round(float(v),4) for v in fit(t,lo,hi,a,b)[0]) for n,lo,hi in (('kick',.60,.72),('half',.30,.36),('q',.155,.175),('120',.48,.52))],fit(t,.6,.72,a,b)[1])
print('onsets 21-30',[(round(float(v),2)) for v in t if 21<v<30]); print('0-11',[(round(float(v),2)) for v in ons(300,2500,5,.09)[0] if v<11]); print('84-92',[(round(float(v),2)) for v in t if 84<v<92])
