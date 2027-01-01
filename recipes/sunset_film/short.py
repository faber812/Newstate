"""The film under a minute, with the game's sound only, for a song added in the app.   python short.py pic|snd|mux out.mp4"""
import os,subprocess,sys; sys.path[:0]=['projects/ny27/at','.']; import numpy as np
from clock import N,KILL
T='projects/ny27/at/'; DROP=[(2509,2524),(2656,2801),(3520,3606)]      # [from, to): end of the run to the door, standing at the wall between two turns, first second of the dawn
KEEP=[(a,b) for a,b in zip([0]+[d[1] for d in DROP],[d[0] for d in DROP]+[N])]; M=sum(b-a for a,b in KEEP)
def new(F): return F-sum(min(max(F-a,0),b-a) for a,b in DROP)
def pic(o,mb=20.):
    DAY='lt(n,1880)+gte(n,3520)'; YARD='between(n,2524,2939)'; L=[f'{T}pc/{a:05d}.mkv' for a in range(0,N,40)]; open(T+'t/list_s.txt','w').write(''.join(f"file '{os.path.abspath(p)}'\nduration {40/60:.9f}\n" for p in L)); off='+'.join(f'between(n,{a},{b-1})' for a,b in DROP)
    subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',T+'t/list_s.txt','-an','-vf',f"setpts=N/(60*TB),scale=in_color_matrix=bt601:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=gbrp16le,lut3d={T}t/day.cube:interp=tetrahedral:enable='{DAY}',lut3d={T}t/yard.cube:interp=tetrahedral:enable='{YARD}',lut3d={T}t/dark.cube:interp=tetrahedral:enable='not({DAY}+{YARD})',select='not({off})',setpts=N/(60*TB),scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",'-r','60','-c:v','libx264','-preset','medium','-profile:v','high','-b:v',f'{mb}M','-maxrate',f'{mb*1.4}M','-bufsize',f'{mb*2}M','-g','60','-bf','2','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv',o],check=True)
def snd():
    import soundfile as sf,pyloudnorm; from studio.mix import limit; from sound2 import aac
    SR=48000; g=sf.read(T+'t/g.wav')[0].T.astype(np.float32); k=int(.012*SR); out=g[:,:KEEP[0][1]*800].copy()
    for a,b in KEEP[1:]:                       # equal power over 24 ms, the clock stays exact
        q=g[:,a*800:min(b*800,g.shape[1])].copy(); w=np.linspace(0,1,2*k,dtype=np.float32)
        prev=KEEP[[s for s,_ in KEEP].index(a)-1][1]*800; A=g[:,prev-k:prev+k]; B=g[:,a*800-k:a*800+k]; m=A*np.cos(w*np.pi/2)+B*np.sin(w*np.pi/2); out[:,-k:]=m[:,:k]; q[:,:k]=m[:,k:]; out=np.concatenate([out,q],1)
    n=M*800; out=out[:,:n] if out.shape[1]>=n else np.pad(out,((0,0),(0,n-out.shape[1]))); x=limit(out*10**(1.5/20),-1.6); u=aac(x,T+'t/game_s.m4a'); m_=pyloudnorm.Meter(SR); print('game only: %.1f LUFS, encoded peak %.1f dB, %.3f s of %.3f'%(m_.integrated_loudness(x.T),20*np.log10(u.max()),x.shape[1]/SR,M/60)); sf.write(T+'t/game_s.wav',x.T,SR,subtype='PCM_24')
def mux(o): subprocess.run(['ffmpeg','-v','error','-y','-i',T+'t/short_pic.mp4','-i',T+'t/game_s.m4a','-map','0:v','-map','1:a','-c','copy','-movflags','+faststart',o],check=True)
if __name__=='__main__':
    print('frames',M,'%.3f s'%(M/60),'kills',{k:(new(F),round(new(F)/60,2),new(F)%40) for k,F in KILL.items()},'dawn at',new(3606)); c=sys.argv[1]
    if c=='pic': pic(T+'t/short_pic.mp4')
    if c=='snd': snd()
    if c=='mux': mux(sys.argv[2])
