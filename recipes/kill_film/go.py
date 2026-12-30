"""Renders a shot: python go.py module out_dir from to step  (module.shot(scale=1).frame(i) -> rgb). Finished frames are kept, so a stopped job goes on."""
import sys,os,time,importlib,cv2; sys.path[:0]=['projects/film02','.']
m,d,a,b,st=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); os.makedirs(d,exist_ok=True); s=importlib.import_module(m).shot(); T=time.time(); n=0
for i in range(a,b,st):
    p=f'{d}/{i:06d}.png'
    if os.path.exists(p): continue
    f=s.frame(i); cv2.imwrite(d+f'/.{i}.png',f[...,::-1],[16,1]); os.replace(d+f'/.{i}.png',p); n+=1; print(i,'%.1f s a frame'%((time.time()-T)/n),flush=True)
