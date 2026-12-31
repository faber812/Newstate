"""Frames of the recording stretched to 1920x1080, light arithmetic, small helpers."""
import subprocess,cv2,numpy as np
W,H=1920,1080; SRC='projects/ny27/src.mp4'; LUM=np.float32([.2126,.7152,.0722])
def rd(a,b,w=W,h=H,pix='rgb24'):
    """source frames a..b-1 one after another (the same reader for every script: numbers never differ)"""
    p=subprocess.Popen(['ffmpeg','-v','error','-ss',f'{max(a/60-.004,0):.5f}','-i',SRC,'-frames:v',str(b-a),'-vf',f'scale={w}:{h}:flags=lanczos','-f','rawvideo','-pix_fmt',pix,'-'],stdout=subprocess.PIPE,bufsize=1<<24)
    while True:
        d=p.stdout.read(w*h*3)
        if len(d)<w*h*3: break
        yield np.frombuffer(d,np.uint8).reshape(h,w,3)
    p.stdout.close(); p.wait()
ln=lambda x:np.power(np.clip(x,0,1),2.2,dtype=np.float32); un=lambda x:np.power(np.clip(x,0,1),1/2.2,dtype=np.float32)
def ss(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
