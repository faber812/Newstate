"""The whole film. python asm.py seg N N ...   one beat (40 frames) a file; python asm.py list ; python asm.py final out.mp4 ; python asm.py look out.jpg cols width F F ..."""
import sys,os,subprocess,time,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from tl import *; import film; from studio.video import Writer
T='projects/ny27/tmp/'; TREE=((0,240),(2100,2160),(4000,4640))
def at(F):
    if any(a<=F<b for a,b in TREE):
        g=cv2.imread(T+f'tree/{F:05d}.png'); assert g is not None,F; return g[...,::-1]
    return film.pic(F)
def need(n):
    """files segment n still waits for"""
    M=[]
    for F in range(n*40,min(n*40+40,END)):
        k=kill(F); p=T+f'tree/{F:05d}.png' if any(a<=F<b for a,b in TREE) else T+f'lit/{F:05d}.png' if k else None
        if not p:                                             # a slow piece of the day needs its in-between picture
            n_=scene(F); q=src(n_,F); u=q-np.floor(q+1e-6)
            if .04<=u<=.96 and speed(n_,F)<=1.25: p=film.day(q)
        if p and not os.path.exists(p): M.append(F)
    return M
if __name__=='__main__':
    c=sys.argv[1]
    if c=='seg':
        os.makedirs(T+'seg',exist_ok=True); N=[int(a) for a in sys.argv[2:]] or range(END//40)
        for n in N:
            p=T+f'seg/{n:03d}.mp4'
            if (os.path.exists(p) and not os.environ.get('FORCE')) or need(n): continue
            t=time.time(); w=Writer(p[:-4]+f'.{os.getpid()}.tmp.mp4',1920,1080,60)
            for F in range(n*40,min(n*40+40,END)): w(np.ascontiguousarray(at(F)))
            w.close(); os.replace(p[:-4]+f'.{os.getpid()}.tmp.mp4',p); print('seg',n,'%.1fs'%(time.time()-t),flush=True)
        print('ALLSEG')
    elif c=='list': print('missing',[(n,len(need(n))) for n in range(END//40) if not os.path.exists(T+f'seg/{n:03d}.mp4')])
    elif c=='final':
        l=T+'seg.txt'; open(l,'w').write(''.join(f"file '{os.path.abspath(T)}/seg/{n:03d}.mp4'\n" for n in range(END//40)))
        subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',l,'-i',T+'mix.wav','-map','0:v','-map','1:a','-c:v','libx264','-preset','medium','-profile:v','high','-b:v','20M','-maxrate','28M','-bufsize','40M','-g','60','-bf','2','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv','-c:a','aac','-b:a','320k','-movflags','+faststart','-frames:v',str(END),'-t',f'{END/60:.5f}',sys.argv[2]],check=True); print('done')
    else:
        O=[]; c,w=int(sys.argv[3]),int(sys.argv[4])
        for F in sys.argv[5:]: g=cv2.resize(at(int(F))[...,::-1],(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(g,f'F{F}',(8,24),0,.7,(0,255,255),2); O.append(g)
        while len(O)%c: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,88])
