"""The film with nine frames more in front and nine less behind: only the first and the last group of pictures are encoded anew, the rest is copied.  -> tmp/pic6.mp4"""
import subprocess,os,cv2,numpy as np
P='/home/user/Newstate/projects/bad05/'; T=P+'tmp/rc/'; os.makedirs(T,exist_ok=True); K1,K2,END=63,3593,3633
X='-an -c:v libx264 -profile:v high -level 4.2 -preset medium -crf 16 -maxrate 25M -bufsize 50M -pix_fmt yuv420p -g 120 -bf 2 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv -video_track_timescale 15360'.split()
run=lambda *a:subprocess.run(['ffmpeg','-v','error','-y',*map(str,a)],check=True)
# the nine new frames in the same colours as film.py writes them
w=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','60','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','veryfast','-crf','6','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv',T+'pre.mkv'],stdin=subprocess.PIPE)
for k in range(159,168): w.stdin.write(cv2.imread(P+f'pre/{k}.jpg').tobytes())
w.stdin.close(); assert w.wait()==0
run('-i',T+'pre.mkv','-i',P+'tmp/all.mkv','-filter_complex',f'[1:v]trim=start_frame=0:end_frame={K1},setpts=PTS-STARTPTS[b];[0:v]setpts=PTS-STARTPTS[a];[a][b]concat=n=2:v=1[v]','-map','[v]',*X,T+'a.mp4')
run('-ss','%.6f'%(K1/60),'-i',P+'tmp/pic.mp4','-map','0:v','-c','copy','-frames:v',K2-K1,'-avoid_negative_ts','make_zero','-video_track_timescale',15360,T+'b.mp4')
run('-ss','%.6f'%((K2-.5)/60),'-i',P+'tmp/all.mkv','-frames:v',END-K2,*X,T+'c.mp4')
L=[('a',K1+9),('b',K2-K1),('c',END-K2)]
for n,c in L:
    q=int(subprocess.run(['ffprobe','-v','error','-count_packets','-select_streams','v','-show_entries','stream=nb_read_packets','-of','csv=p=0',T+n+'.mp4'],capture_output=True,text=True).stdout.strip().strip(',')); assert q==c,(n,q,c)
open(T+'all.txt','w').write(''.join(f"file '{T}{n}.mp4'\nduration {c/60:.6f}\n" for n,c in L)); run('-f','concat','-safe',0,'-i',T+'all.txt','-c','copy',P+'tmp/pic6.mp4'); print('frames',sum(c for _,c in L))
