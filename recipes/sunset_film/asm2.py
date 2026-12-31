"""all pieces and the sound into the film: python asm2.py out.mp4 [mbps]"""
import os,subprocess,sys; sys.path[:0]=['projects/ny27/at']; from clock import N
T='projects/ny27/at/'; mb=float(sys.argv[2]) if len(sys.argv)>2 else 20.; L=[f'{T}pc/{a:05d}.mkv' for a in range(0,N,40)]; miss=[p for p in L if not os.path.exists(p)]
if miss: print('missing',miss); sys.exit(1)
open(T+'t/list.txt','w').write(''.join(f"file '{os.path.abspath(p)}'\nduration {40/60:.9f}\n" for p in L))
subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',T+'t/list.txt','-i',T+'t/mix.wav','-map','0:v','-map','1:a','-vf','setpts=N/(60*TB),scale=in_color_matrix=bt601:out_color_matrix=bt709:in_range=tv:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p','-r','60','-c:v','libx264','-preset','medium','-profile:v','high','-b:v',f'{mb}M','-maxrate',f'{mb*1.4}M','-bufsize',f'{mb*2}M','-g','60','-bf','2','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv','-c:a','aac','-b:a','320k','-movflags','+faststart','-frames:v',str(N),'-t',f'{N/60:.5f}',sys.argv[1]],check=True); print('done',os.path.getsize(sys.argv[1])//1000000,'MB')
