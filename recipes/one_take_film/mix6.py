"""The film's sound with the new song: song + the game's own sounds.  mix6.py [game dB] [duck high dB] [duck low dB] -> tmp/film6.wav
Film second 0 = film frame -9.  Under a shot only the upper half of the song gives way (that is where the shots live), its bass and body stay."""
import sys; sys.path[:0]=['projects/bad05','.']
import numpy as np,soundfile as sf,pyloudnorm
from scipy.ndimage import maximum_filter1d,uniform_filter1d
from scipy.signal import butter,sosfiltfilt
from edl import KILLS
from studio.mix import limit
from studio.video import sound
from sndlist import SND
# two fights with a quiet gun: 12-15 dB below the rest in the recording, raised so that their kills are heard (recorded frames from-to, dB); both places begin and end in silence
UP=[(3680,3805,8.),(3995,4160,8.)]
SR=48000; P='/home/user/Newstate/projects/bad05/'; LAG=4.7; PRE=9; N=3642; LEN=N/60; n=int(LEN*SR)
def game():
    G=np.zeros((2,n),np.float32); g=P+'snd/game.wav'
    for j,(i0,s0,s1,db,*r) in enumerate(SND):
        if j==0: i0,s0=i0-PRE,s0-PRE          # the car is heard from the new first frame on
        fd=r[0] if r else .02; parts=[(s0,s1,0.)]
        for a,e,u in UP:
            if s0<=a<s1: parts=[(s0,a,0.),(a,min(e,s1),u)]+([(e,s1,0.)] if e<s1 else [])
        for p0,p1,u in parts: put(G,g,i0+p0-s0,p0,p1,db+u,fd if p0==s0 else .004,fd if p1==s1 else .004)
    return G
def put(G,g,i0,s0,s1,db,fa,fb):
    if 1:
        y=sound(g,SR,start=(s0+LAG)/60,dur=(s1-s0)/60); f=int(fa*SR); y[:,:f]*=np.linspace(0,1,f); f=int(fb*SR); y[:,-f:]*=np.linspace(1,0,f); q=int((i0+PRE)/60*SR); m=min(y.shape[1],n-q)
        if m>0: G[:,q:q+m]+=y[:,:m]*10**(db/20)
def tame(G,T=-14.,ratio=2.5):
    """explosions and the loudest bursts come down to the song's own level: 30 ms loudness above T shrinks by the ratio"""
    k=int(.03*SR); e=10*np.log10(uniform_filter1d((G**2).mean(0),k)+1e-9); r=-np.maximum(e-T,0)*(1-1/ratio); r=-uniform_filter1d(maximum_filter1d(-r,int(.03*SR)),int(.02*SR)); return G*(10**(r/20)).astype(np.float32)
if __name__=='__main__':
    gdb,dh,dl=(float(v) for v in (sys.argv[1:4]+['0','3.5','1'][len(sys.argv)-1:])); M=pyloudnorm.Meter(SR); s=sf.read(P+'song/film.wav')[0].T[:,:n]; G=tame(game()*10**(gdb/20))
    print('before mixing: song %.1f, game %.1f LUFS'%(M.integrated_loudness(s.T),M.integrated_loudness(G.T)))
    env=uniform_filter1d(maximum_filter1d(np.abs(G).max(0),int(.05*SR)),int(.03*SR)); c=np.clip(env/.30,0,1); so=butter(2,900,'low',fs=SR,output='sos'); lo=sosfiltfilt(so,s); hi=s-lo; S=lo*10**(-dl*c/20)+hi*10**(-dh*c/20); x=S+G
    fo=int(.06*SR); x[:,-fo:]*=np.linspace(1,0,fo)
    k=1.
    for _ in range(4): y=limit(x*k,-1.2); k*=10**((-14-M.integrated_loudness(y.T))/20)
    y=limit(x*k,-1.2); sf.write(P+'tmp/film6.wav',y.T,SR,subtype='PCM_24'); print('film %.1f LUFS, peak %.1f dB'%(M.integrated_loudness(y.T),20*np.log10(np.abs(y).max())))
    b=butter(4,[1500,9000],'bandpass',fs=SR,output='sos'); sh,gh=sosfiltfilt(b,S),sosfiltfilt(b,G); q=int(.02*SR); lv=lambda z,t0,t1:10*np.log10((z[:,int(max(t0,0)*SR):int(t1*SR)][:,:int((t1-max(t0,0))*SR)//q*q].reshape(2,-1,q)**2).mean((0,2))+1e-9)
    print('kill: loudest shot in the 0.8 s up to the kill against the song there, 1.5-9 kHz, dB | whole band, dB')
    for a,f in KILLS.items():
        f=2305 if a=='8b' else f; t=(f+PRE)/60; u=lv(gh,t-.8,t+.1).max()-np.median(lv(sh,t-.8,t+.1)); w=lv(G,t-.8,t+.1).max()-np.median(lv(S,t-.8,t+.1)); print('  %s %.2f s  %+.1f | %+.1f'%(a,t,u,w),end=';')
    print()
