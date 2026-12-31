"""Song under the shots, the game's sound without a break on the film's own clock.  python sound2.py -> t/mix.wav"""
import sys; sys.path[:0]=['projects/ny27/at','.']; from clock import *; import soundfile as sf
from scipy.signal import resample_poly,butter,sosfilt,sosfiltfilt,fftconvolve
from scipy.ndimage import maximum_filter1d,uniform_filter1d
import pyloudnorm; from studio.video import sound; from studio.mix import limit
SR=48000; L=N/60; M=int(round(L*SR)); T='projects/ny27/at/t/'
raw=sound('projects/ny27/src.mp4',SR).astype(np.float32); y,r=sf.read('projects/ny27/tmp/game.wav'); cl=resample_poly(y.T,SR//100,r//100,axis=1).astype(np.float32); n=min(raw.shape[1],cl.shape[1]); raw,cl=raw[:,:n],cl[:,:n]
# a short tail for the cleaned part: what was cut away under the old music
rng=np.random.default_rng(2); k=int(.42*SR); ir=rng.normal(0,1,(2,k)).astype(np.float32)*np.exp(-np.arange(k)/SR/.095); ir=sosfilt(butter(2,[180,4200],'bandpass',fs=SR,output='sos'),ir,axis=1); ir/=np.sqrt((ir**2).sum(1,keepdims=True)); tail=np.stack([fftconvolve(cl[c],ir[c])[:n] for c in (0,1)]).astype(np.float32); cl=cl+tail*.26
w=np.clip((np.arange(n)/SR-20.28)/.22,0,1); src_=raw*np.sqrt(1-w)+cl*np.sqrt(w)
SH=1.5      # the song stands this much above the shots
GAIN=dict(A=0.,B=0.,C=1.,D=1.,E=4.,F=9.,G=6.,H=3.)
def game():
    g=np.zeros((2,M+SR),np.float32); X=np.arange(n)
    for s in 'ABCDEFGH':
        S=[q for q in SEG if q[4]==s]; b=[q[0] for q in S]+[S[-1][1] if s!='H' else 3480]; v=[q[2] for q in S]+[S[-1][2]+(b[-1]-S[-1][0])*S[-1][3]]; i0=int((b[0]/60-.03)*SR); i1=int((b[-1]/60+.12)*SR); i0=max(i0,0); t=np.arange(i0,i1)/SR*60; p=np.interp(t,b,v); p=np.where(t<b[0],v[0]+(t-b[0]),np.where(t>b[-1],v[-1]+(t-b[-1]),p))/60*SR; x=np.stack([np.interp(p,X,src_[c]) for c in (0,1)]).astype(np.float32); f=np.ones(len(t)); a=np.clip((t-(b[0]-1.8))/1.8,0,1) if b[0] else 1.; z=np.clip((b[-1]+7.2-t)/7.2,0,1)**1.5; x*=(f*a*z*10**(GAIN[s]/20)).astype(np.float32); pk=np.percentile(np.abs(x),99.95); print(s,'src %.2f-%.2f s'%(v[0]/60,v[-1]/60),'peak %.2f'%pk,end=' | '); g[:,i0:i1]+=x
    print(); return g[:,:M]
ACC=dict(k1=(.080,-7),k2=(.068,-7),k4=(.052,-4),k6=(-.064,-5),k8=(-.128,-5)); LOW=dict(k4=(-.092,-6))      # a neighbouring shot of the same burst lends its crack to the kill and steps back itself
def crack(g,c,w=.028):
    w=int(w*SR); c=int(c*SR); e=np.abs(sosfilt(butter(2,1200,'highpass',fs=SR,output='sos'),g[:,c-w-2400:c+w],axis=1)).max(0)[2400:]; return c-w+int(np.argmax(np.diff(np.convolve(e,np.ones(96)/96,'same'))))
def accent(g):
    for k,(dt,db) in list(ACC.items())+list(LOW.items()):
        t=KILL[k]/60; c=crack(g,t+dt,.012 if (k,(dt,db)) in LOW.items() else .028); a,b=c-int(.004*SR),c+int(.066*SR); x=g[:,a:b].copy(); n=x.shape[1]; f=np.ones(n); f[:96]=np.linspace(0,1,96); m=int(.03*SR); f[-m:]=np.linspace(1,0,m)**1.2; q=np.full(n,10**(db/20)); r=240; q[:r]=np.linspace(1,q[r],r); q[-r:]=np.linspace(q[-r],1,r); g[:,a:b]*=q
        if (k,(dt,db)) not in LOW.items() or ACC.get(k)==(dt,db):
            i=int(t*SR)-int(.004*SR); g[:,i:i+n]=g[:,i:i+n]*(1-.45*f)+x*f*1.12
        print('accent',k,'%+.0f ms'%((c/SR-t)*1000),end=' ')
    print(); return g
def aac(x,o):
    import subprocess; sf.write(T+'tmp.wav',x.T,SR,subtype='FLOAT'); subprocess.run(['ffmpeg','-v','error','-y','-i',T+'tmp.wav','-c:a','aac','-b:a','320k','-aac_pns','0','-aac_is','0',o],check=True); y=sound(o,SR); return np.abs(resample_poly(y,4,1,axis=1)).max(0)
if __name__=='__main__':
    g=accent(game()); m=pyloudnorm.Meter(SR); BL=lambda v:sosfilt(butter(1,60,'highpass',fs=SR,output='sos'),v,axis=1)
    def mom(v,h=.4):
        k=int(h*SR); q=v.mean(0)[:M//k*k].reshape(-1,k); return 10*np.log10((BL(v)[:,:M//k*k].reshape(2,-1,k)**2).mean((0,2))+1e-9)
    g=np.where(np.abs(g)>.62,np.sign(g)*(.62+.30*np.tanh((np.abs(g)-.62)/.30)),g)
    s=sound('projects/ny27/song/song.m4a',SR,start=SONG0,dur=L+.2)[:,:M].astype(np.float32); s=sosfiltfilt(butter(2,34,'highpass',fs=SR,output='sos'),s,axis=1); lo=sosfiltfilt(butter(2,95,'lowpass',fs=SR,output='sos'),s,axis=1); s=s-lo*(1-10**(-3.5/20)); m=pyloudnorm.Meter(SR); s=s*10**((-17.0-m.integrated_loudness(s.T))/20); a,b=mom(g),mom(s); hot=np.sort(a)[-25:].mean(); full=np.sort(b)[-60:].mean(); k_=10**((full-SH-hot)/20); g*=k_; print('shots (loudest 10 s) %.1f, song there %.1f -> game moved by %.1f dB'%(hot,full,full-SH-hot))
    fi=int(.006*SR); s[:,:fi]*=np.linspace(0,1,fi); fo=int(1.25*SR); s[:,-fo:]*=np.cos(np.linspace(0,np.pi/2,fo))**1.3
    env=uniform_filter1d(maximum_filter1d(np.abs(g).max(0),int(.045*SR)),int(.03*SR)); duck=10**(-2.0*np.clip(env/.30,0,1)/20); x=s*duck+g
    x=x*10**((-14.-m.integrated_loudness(x.T))/20); x=limit(x,-2.0)
    for it in range(7):
        u=aac(x,T+'mix.m4a'); c=10**(-.9/20); bad=u>c; print('encoded peak %.1f dB, %d places'%(20*np.log10(u.max()),len(np.unique(np.where(bad)[0]//9600))),end=' | ')
        if not bad.any(): break
        n4=len(u)//4; pk=u[:n4*4].reshape(-1,4).max(1); need=np.minimum(1,c*.93/np.maximum(pk,1e-6)); need[pk<=c]=1; w=int(.006*SR); from scipy.ndimage import minimum_filter1d; q=uniform_filter1d(minimum_filter1d(need,2*w+1),w); q=np.concatenate([q,np.ones(max(0,x.shape[1]-len(q)))])[:x.shape[1]]; x=x*q
    print(); print('loudness %.1f, song alone %.1f, peak %.2f'%(m.integrated_loudness(x.T),m.integrated_loudness((s).T),np.abs(x).max()))
    sf.write(T+'mix.wav',x.T,SR,subtype='PCM_24'); sf.write(T+'g.wav',g.T,SR); sf.write(T+'s.wav',(s*duck).T,SR)
    db=lambda v:20*np.log10(v+1e-6); q=int(.05*SR); print('kill: shot peak within 0.12 s, song level there')
    for k_,F in KILL.items(): i=int(F/60*SR); e=np.abs(g[:,i-int(.10*SR):i+int(.12*SR)]).max(); ss_=np.sqrt((s*duck)[:,i-q:i+q*2].mean(0)**2).mean(); print(k_,'%.0f / %.0f'%(db(e),db(ss_)),end='  ')
    h=int(SR*2/3); A=np.sqrt((g.mean(0)[:M//h*h].reshape(-1,h)**2).mean(1)); B=np.sqrt(((s*duck).mean(0)[:M//h*h].reshape(-1,h)**2).mean(1)); print('\nbeat: game',' '.join('%d'%v for v in db(A)),'\nbeat: song',' '.join('%d'%v for v in db(B)))
