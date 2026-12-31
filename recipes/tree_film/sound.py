"""The song and the game's own shots on the film's clock. python sound.py -> tmp/mix.wav"""
import sys,numpy as np,soundfile as sf; sys.path[:0]=['projects/ny27','.']; from tl import *; from studio.mix import mix,SR; from studio.video import sound
from scipy.signal import resample_poly,butter,sosfilt
T='projects/ny27/tmp/'; SONG='projects/ny27/song/song.m4a'; L=END/60; N=int(round(L*SR)); A0=6.7237; CUT=4000/60; B0=.057+128*2/3
GAIN=dict(s1=0,s2=0,s3=0,s4=0,s5=1,s6=11,s8=7,s9=2); KG=dict(k6=13,k7=11,k8=8)
def song():
    a=sound(SONG,SR,start=A0,dur=CUT+.5)[:,:int((CUT+.42)*SR)]; b=sound(SONG,SR,start=B0-.02,dur=L-CUT+.1); o=np.zeros((2,N),np.float32); n=int(CUT*SR); m=a.shape[1]-n; f=np.linspace(1,0,m)**1.6; a[:,n:]*=f; o[:,:a.shape[1]]+=a; s=n-int(.02*SR); k=int(.012*SR); b[:,:k]*=np.linspace(0,1,k); q=min(b.shape[1],N-s); o[:,s:s+q]+=b[:,:q]; return o
def runs():
    """pieces that run at the speed of the recording: film second, source second, length"""
    R=[]
    for n,(a,b,_) in SC.items():
        c=C[n]; v=np.abs(np.diff(c)-1)<.02; i=0
        while i<len(v):
            if v[i]:
                j=i
                while j<len(v) and v[j]: j+=1
                if j-i>12: R.append((n,(a+i)/60,c[i]/60,(j-i)/60))
                i=j
            i+=1
    return R
ACC=dict(k1=(.095,-7),k4=(-.08,-4))                       # a neighbouring shot of the burst is louder than the one that decides: it lends its crack to the kill and steps back itself
def accent(g):
    for k,(dt,db) in ACC.items():
        t=KILL[k][1]/60; w=int(.030*SR); c=int((t+dt)*SR); e=np.abs(g[:,c-w:c+w]).max(0); c=c-w+int(np.argmax(np.diff(np.convolve(e,np.ones(96)/96,'same')))); a,b=c-int(.004*SR),c+int(.066*SR); x=g[:,a:b].copy(); n=x.shape[1]; f=np.ones(n); f[:96]=np.linspace(0,1,96); m=int(.03*SR); f[-m:]=np.linspace(1,0,m)
        q=np.ones(n); r=240; q[:]=10**(db/20); q[:r]=np.linspace(1,q[r],r); q[-r:]=np.linspace(q[-r],1,r); g[:,a:b]*=q; i=int(t*SR)-int(.004*SR); g[:,i:i+n]+=x*f*1.1; print('accent',k,'shot at %+.0f ms'%((c/SR-t)*1000))
    a,b=int((560/60+.070)*SR),int((560/60+.46)*SR); q=np.full(b-a,.2); r=int(.012*SR); q[:r]=np.linspace(1,.2,r); q[-4*r:]=np.linspace(.2,1,4*r); g[:,a:b]*=q      # kill 1: the picture is slow by now, the rest of the burst goes under
    return g
def game():
    y,r=sf.read(T+'game.wav'); y=resample_poly(y.T,SR//100,r//100,axis=1).astype(np.float32); g=np.zeros((2,N+SR),np.float32); info=[]
    for n,t,s,d in runs():
        k=next((k for k,(q,F) in KILL.items() if abs(t+d-F/60)<.12 and SC[n][0]<=F<SC[n][1]),None); tail=.42 if k else .06; x=y[:,int(s*SR):int((s+d+tail)*SR)].copy(); m=x.shape[1]; f=int(.03*SR); x[:,:f]*=np.linspace(0,1,f); e=int(tail*SR); x[:,-e:]*=np.linspace(1,0,e)**1.5; gn=KG.get(k,GAIN[n]); x*=10**(gn/20); p=np.percentile(np.abs(x),99.9)
        if p>.5: x*=.5/p
        i=int(round(t*SR)); g[:,i:i+m]+=x[:,:max(g.shape[1]-i,0)]; info.append((n,k,round(t,2),round(s,2),round(d,2),round(float(np.abs(x).max()),2)))
    return accent(g)[:,:N],info
if __name__=='__main__':
    sf.write(T+'songcut.wav',song().T,SR,subtype='FLOAT'); g,info=game(); g=np.tanh(g*1.05); sf.write(T+'shots.wav',g.T,SR,subtype='FLOAT'); [print(*i) for i in info]
    j=dict(length=L,fade_out=.10,song=dict(file=T+'songcut.wav',**{'in':0},gain_db=0),game=[dict(file=T+'shots.wav',at=0,out=L,fade=.001,gain_db=-1.,**{'in':0})],duck_db=4,dips=[[F/60-.004,4,.05,.16] for k,(s,F) in KILL.items()],lufs=-11,peak_db=-2.4); x,lu,p=mix(j); sf.write(T+'mix.wav',x.T,SR,subtype='PCM_24'); print('loudness %.1f peak %.1f length %.2f'%(lu,p,x.shape[1]/SR))
    m=np.abs(x).mean(0); n=int(SR*2/3); e=20*np.log10(np.sqrt((x.mean(0)[:len(m)//n*n].reshape(-1,n)**2).mean(1))+1e-6); print('level by beat',' '.join('%d'%v for v in e))
