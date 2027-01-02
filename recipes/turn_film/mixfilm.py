"""The film's sound: song + the game's own sounds from the recording.  python mixfilm.py -> tmp/film.wav, tmp/film_game.wav (without the song)"""
import sys,json; sys.path[:0]=['projects/edit04','.']
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt
from edl import *
from studio.mix import mix
from studio.video import sound
SR=48000; P='projects/edit04/'; g=P+'game.wav'; clips=[]; G0=sound(g,SR)
def add(i0,s0,s1,db=.5,fade=.03,file=g): clips.append({'file':file,'in':s0/60,'out':s1/60,'at':i0/60,'gain_db':db,'fade':fade})
GAIN=dict(S6=-1.,S3=7.,S4=0.,S1=0.,S7=8.,S2=6.,S2b=5.,S8=.5)
add(0,1783,1948,4.,.05); add(221,2640,2901,1.)
for n,a,b,o in SEG:
    if n in('piece','S5') or isinstance(o,str): continue
    add(a,a+o,min(b+o,4513),GAIN.get(n,.5))
# the falling wall: the room goes on sounding, the wall lands with the recording's own blast, slowed down so that it is heavy
WA,WB,SLAM,ROOF=837,1014,881,925
def at(t): i=np.clip(t*SR,0,G0.shape[1]-2); k=i.astype(int); f=(i-k).astype(np.float32); return G0[:,k]*(1-f)+G0[:,k+1]*f
def boom():
    t=np.arange(int(1.35*SR))/SR; a=at(11.405+t*.56); lo=sosfiltfilt(butter(4,420,'lowpass',fs=SR,output='sos'),a); b=at(11.43+t*.9); hi=sosfiltfilt(butter(2,[300,5000],'bandpass',fs=SR,output='sos'),b)*np.exp(-t/.16); y=(lo*1.5+hi*.6)*np.exp(-np.maximum(t-.25,0)/.35); y[:,:96]*=np.linspace(0,1,96); return (y/np.abs(y).max()*.42).astype(np.float32)
sf.write(P+'tmp/slam.wav',boom().T,SR,subtype='FLOAT'); add(WA,1015,1100,5.,.05); add(ROOF,1488,1577,3.,.05); clips.append({'file':P+'tmp/slam.wav','in':0,'out':1.35,'at':SLAM/60-.004,'gain_db':0,'fade':.002})
# stopped time: the sound runs down like a tape, is silent, starts again with the picture
def tape():
    n=int((2033-1900)/60*SR); y=np.zeros((2,n),np.float32); T=.42; m=int(T*SR); t=np.arange(m)/SR; v=(1-t/T)**1.3; p=685/60+np.cumsum(v)/SR; y[:,:m]=at(p)*np.clip((T-t)/.08,0,1); T=.16; m=int(T*SR); t=np.arange(m)/SR; v=(t/T)**1.2; c=np.cumsum(v)/SR; y[:,-m:]=at(686/60-c[-1]+c)*np.clip(t/.05,0,1); return y
sf.write(P+'tmp/tape.wav',tape().T,SR,subtype='FLOAT'); clips.append({'file':P+'tmp/tape.wav','in':0,'out':(2033-1900)/60,'at':1900/60,'gain_db':GAIN['S2'],'fade':.002})
if __name__=='__main__':
    j={'length':N/60,'song':{'file':P+'song/film.wav','in':0,'gain_db':0},'game':clips,'duck_db':1.5,'dips':[],'lufs':-14,'peak_db':-1.2,'fade_out':.55}; json.dump(j,open(P+'mix_film.json','w'),indent=1); x,l,p=mix(j); sf.write(P+'tmp/film.wav',x.T,48000,subtype='PCM_24'); print('film %.1f LUFS, true peak %.1f dB'%(l,p))
    k=dict(j); sf.write(P+'tmp/silence.wav',np.zeros((SR,2)),SR); s=sound(P+'song/film.wav',48000)[:,:int(N/60*48000)]; G=np.zeros_like(s)
    for c in clips: y=sound(c['file'],48000,start=c['in'],dur=c['out']-c['in']); q=int(c['at']*48000); m=min(y.shape[1],G.shape[1]-q); G[:,q:q+m]+=y[:,:m]*10**(c['gain_db']/20)
    from studio.mix import limit
    import pyloudnorm; M=pyloudnorm.Meter(SR); y=G.copy()
    for _ in range(4): y=limit(y*10**((-16-M.integrated_loudness(y.T))/20),-1.5)
    sf.write(P+'tmp/film_game.wav',y.T,SR,subtype='PCM_24'); print('game only %.1f LUFS, peak %.1f'%(M.integrated_loudness(y.T),20*np.log10(np.abs(y).max())))
    def pk(q,a,b): z=q[:,int(a*SR):int(b*SR)]; n=int(.03*SR); m=z.shape[1]//n; return 10*np.log10((z[:,:m*n].reshape(2,m,n)**2).mean((0,2))+1e-9)
    print('kill: song (1 s) / loudest 30 ms of the game in the second before / at the kill')
    for k_,(u,_) in KILLS.items(): t=F(u)/60; t0=max(t-1,0); print('  %s %.2f s  %.1f / %.1f / %.1f'%(k_,t,10*np.log10((s[:,int(t0*SR):int((t+.1)*SR)]**2).mean()),pk(G,t0,t+.12).max(),pk(G,t-.08,t+.13).max()))
    t=SLAM/60; print('  wall lands %.2f s  song %.1f / game %.1f'%(t,10*np.log10((s[:,int((t-.5)*SR):int((t+.5)*SR)]**2).mean()),pk(G,t-.03,t+.3).max()))
