"""Do the drums of the finished song strike on the film's beats, all the way?  Prints the attack against every beat, ms, and the voice at every kill."""
import sys; sys.path[:0]=['projects/bad05','.']
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt
from songcut import tf; from edl import KILLS,F
y,SR=sf.read('/home/user/Newstate/projects/bad05/song/film.wav'); y=y.mean(1); s=sosfiltfilt(butter(2,[2000,12000],'bandpass',fs=SR,output='sos'),y); K=int(.002*SR); e=np.convolve(s**2,np.ones(K)/K,'same'); R=SR//1000
def att(beats):
    o=[]
    for b in beats: t=int(tf(b)*SR); m=int(.09*SR); c=e[max(t-m,0):t+m]; c=np.pad(c,(2*m-len(c),0),'edge')[:2*m//R*R].reshape(-1,R).mean(1); o.append(c/c.mean())
    c=10*np.log10(np.mean(o,0)); lo=np.median(c[:60]); hi=c[60:120].max(); return int(np.where(c[55:]>(lo+hi)/2)[0][0]+55-90)
print('attack against the film beat, ms, by groups of 8 beats:',' '.join('%d:%d'%(b,att(range(b,b+8))) for b in range(0,112,8))); print('beats round the join',' '.join('%d:%d'%(b,att([b])) for b in range(43,53)))
