"""Is every picture of the new file the right one?  Small grey copies of pic6.mp4 and of the whole film, frame against frame."""
import subprocess,numpy as np,threading
P='/home/user/Newstate/projects/bad05/tmp/'; R={}
def rd(n): R[n]=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-threads','2','-i',P+n,'-vf','scale=160:90:flags=area','-pix_fmt','gray','-f','rawvideo','-'],capture_output=True).stdout,np.uint8).reshape(-1,90,160).astype(np.int16)
T=[threading.Thread(target=rd,args=(n,)) for n in ('pic6.mp4','all.mkv')]; [t.start() for t in T]; [t.join() for t in T]
a,b=R['pic6.mp4'],R['all.mkv']; print('frames',len(a),len(b)); d=np.abs(a[9:]-b[:len(a)-9]).mean((1,2)); e=np.abs(a[9:]-b[1:len(a)-8]).mean((1,2)); st=np.abs(np.diff(a,axis=0)).mean((1,2)); print('against the right frame: mean %.2f max %.2f at %d; against its neighbour: mean %.2f'%(d.mean(),d.max(),d.argmax(),e.mean())); print('first steps',st[:14].round(1),'last',st[-8:].round(1),'end to start %.1f'%np.abs(a[-1]-a[0]).mean(),'repeats',np.where(st<.12)[0])
