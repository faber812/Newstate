"""Song + the game's own shots, each on the frame where it is seen. python sound.py [last film frame] [out.wav]
Every shot is cut out of the cleaned recording on its own (the old music between the shots never gets in); where the old music
covers the shots (c8, c11-c13) the shots of the same recording's clean scenes are used."""
import sys,json,numpy as np,soundfile as sf; sys.path[:0]=['projects/film02','.']
from film import SC,KILL,times,END; from studio.mix import mix,SR
from studio.video import sound
G='projects/film02/tmp/snd/game.wav'; LAG=.036
r=lambda a,b,d:[round(float(x),3) for x in np.arange(a,b+1e-6,d)]
SHOTS=dict(
 c1=[4.633,4.717,4.80,4.883,4.967,5.05,5.117,5.2,5.283],c2=[8.383,8.60],c3=[12.083],
 c4=r(18.80,20.08,.0555),c5=r(22.883,24.32,.0555),c6=[29.10,29.283,29.567],c7=r(32.75,34.44,.0645),c8=[36.167],
 c9=r(39.9,41.1,.1),c10=r(42.717,44.02,.1),c11=r(47.45,48.2,.0915),c12=r(50.867,51.62,.0915),c13=r(54.967,55.92,.0865))
RIFLE=[(4.664,.085),(4.884,.055),(5.076,.085),(5.162,.10),(5.271,.10),(5.377,.10)]; LAST=(5.736,.62); SNIPE=(12.248,.70); PUMP=(29.388,.16); BOOM=[('c2',.20,4.5),('c3',.20,2.5),('c4',.16,1),('c5',.20,4.5),('c7',.16,1.5),('c8',.24,5.5),('c9',.20,2),('c10',.16,2),('c11',.20,2),('c13',.16,1)]
def place(n):
    """film time of a source second in a scene"""
    f,o=times(n); return lambda s:float(np.interp(s*60,np.maximum.accumulate(o+np.arange(len(o))*1e-7),f))/60
def events():
    E=[]                                                          # (film second, in, length, gain dB, peak wanted)
    f=place('c1'); E.append((217/60,0.,4.56,-4,None))                 # the car
    for n,T in SHOTS.items():
        f=place(n); a,b,_=SC[n]; kill=KILL[n]/60; F=[f(t) for t in T]; F=[kill if abs(q-kill)<.05 and n!='c1' else q for q in F]   # within one frame of the recording: right on the kill
        for i,(t,q) in enumerate(zip(T,F)):
            gap=(F[i+1]-q) if i+1<len(F) else .6; sg=(T[i+1]-t) if i+1<len(T) else .6; last=i+1==len(T); hit=abs(q-kill)<.045 or (last and n in('c3','c8')) or (n=='c2' and i==0)
            if n in ('c3','c2'): s,l=SNIPE
            elif n=='c8': s,l=SNIPE
            elif n in ('c11','c12','c13'): s,l=LAST if last else RIFLE[i%6]; l=min(l,max(gap,.05)+.01) if not last else l
            else: s=t+LAG-.006; l=min(gap,sg)+.008 if not last else .5
            after=q>kill+.03; E.append((q-.006,s,l,-7 if after else 0,.62 if not hit else .85))
    E+=[(KILL['c1']/60-.004,LAST[0],LAST[1],1,.85)]                    # the first kill rings out over the flowers
    E+=[((541+t*60-318)/60-.006,t+LAG-.006,.10,-4,.62) for t in (5.367,5.45,5.533,5.60)]   # he falls at full speed, the burst goes on
    E+=[(KILL[n]/60-.006,PUMP[0],PUMP[1],g,.8) for n,l,g in BOOM]          # the hit itself: the man goes down a few frames after the shot, in slow motion that is far away from it
    E+=[(KILL[n]/60-.006,LAST[0],.16,g,.85) for n,g in (('c2',2),('c5',6.5),('c8',4),('c11',2),('c7',1))]   # and a dry crack on top where the song is dense
    return sorted(E)
def build(last=END,out='projects/film02/tmp/snd/mix.wav',lufs=-11):
    y,sr=sf.read(G); y=y.T; L=last/60; N=int(round(L*SR)); g=np.zeros((2,N+SR*2),np.float32); from scipy.signal import resample_poly
    for at,s,l,db,pk in events():
        if at>=L: continue
        x=y[:,int(s*sr):int((s+l)*sr)].copy(); x=resample_poly(x,SR//100,sr//100,axis=1).astype(np.float32); n=x.shape[1]; a,b=int(.0025*SR),int(min(.045,l*.3)*SR); x[:,:a]*=np.linspace(0,1,a); x[:,-b:]*=np.linspace(1,0,b)**1.3
        if pk: m=np.abs(x).max()+1e-6; x*=min(pk/m,10**(11/20))
        i=int(round(at*SR)); g[:,i:i+n]+=x*10**(db/20)
    sf.write('projects/film02/tmp/snd/shots.wav',g[:,:N].T,SR,subtype='FLOAT')
    j=dict(length=L,fade_out=.02 if last>=END else .5,song=dict(file='projects/drop01/song/song.m4a',**{'in':75.07},gain_db=0),game=[dict(file='projects/film02/tmp/snd/shots.wav',at=0,out=L,fade=.001,gain_db=0,**{'in':0})],duck_db=4,dips=[[k/60-.004,8 if n=='c5' else 6 if n in('c2','c8','c11') else 3,.05,.16] for n,k in KILL.items() if k/60<L-.3],lufs=lufs,peak_db=-2.4); x,lu,p=mix(j); sf.write(out,x.T,SR,subtype='PCM_24'); print('%.3f s, %.1f LUFS, true peak %.1f dB'%(x.shape[1]/SR,lu,p),out)
if __name__=='__main__': build(int(sys.argv[1]) if len(sys.argv)>1 else END,sys.argv[2] if len(sys.argv)>2 else 'projects/film02/tmp/snd/mix.wav')
