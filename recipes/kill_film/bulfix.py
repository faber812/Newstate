"""The name on the two flying bullets was mirrored. Only the part of the picture with the bullet is rendered again.
blender python: bulfix.py render bul|dune from to step [threads] -> tmp/<which>/n/NNNN.exr + .txt (the part)
lab python:     bulfix.py merge bul|dune from to                 -> tmp/<which>/rn/NNNN.npy, whole pictures with the right name; frames in between by RIFE"""
import sys,os,time; W=sys.argv[2]; D=f'projects/film02/tmp/{W}/'
if sys.argv[1]=='render':
    import bpy,numpy as np; from mathutils import Vector; from bpy_extras.object_utils import world_to_camera_view as wc
    sys.path.insert(0,'projects/film02'); a,b,st=map(int,sys.argv[3:6]); th=int(sys.argv[6]) if len(sys.argv)>6 else 2
    if W=='bul': import ridge as M; sm,sc=9,.75
    else: import dune as M; sm,sc=8,.70
    s,co,o=M.build(sm,sc,th); os.makedirs(D+'n',exist_ok=True); im=s.render.image_settings; im.media_type='MULTI_LAYER_IMAGE'; im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'; s.render.use_border=True; s.render.use_crop_to_border=False
    for k in range(a,b,st):
        p=f'{D}n/{k:04d}.exr'
        if os.path.exists(p) or not os.path.exists(f'{D}r/{k:04d}.exr'): continue
        P=[]
        for q in (k-.3,k,k+.3): s.frame_set(int(np.floor(q))+10,subframe=float(q-np.floor(q))); P+=[wc(s,co,o.matrix_world@Vector(c)) for c in o.bound_box]
        P=np.array([[v.x,v.y] for v in P if v.z>0]); s.frame_set(k+10)
        if len(P)<8: continue
        x0,y0=P.min(0)-.014; x1,y1=P.max(0)+.014; x0,y0,x1,y1=[float(np.clip(v,0,1)) for v in (x0,y0,x1,y1)]
        if x1-x0<.004 or y1-y0<.004: print(k,'out of the picture',flush=True); continue
        s.render.border_min_x,s.render.border_min_y,s.render.border_max_x,s.render.border_max_y=x0,y0,x1,y1; s.render.filepath=os.path.abspath(p); t=time.time(); bpy.ops.render.render(write_still=True); open(p[:-3]+'txt','w').write(f'{x0} {1-y1} {x1} {1-y0}'); print('PART',k,'%.3f of the picture'%((x1-x0)*(y1-y0)),'%.1fs'%(time.time()-t),flush=True)
else:
    import numpy as np,cv2,OpenEXR,subprocess; from concurrent.futures import ThreadPoolExecutor
    sys.path[:0]=['projects/film02','.']; from fillin import enc,dec,T
    a,b=map(int,sys.argv[3:5]); os.makedirs(D+'rn',exist_ok=True); ex=lambda p:OpenEXR.File(p).channels()['ViewLayer.Combined'].pixels[...,:3].astype(np.float32); old=lambda k:ex(f'{D}r/{k:04d}.exr') if os.path.exists(f'{D}r/{k:04d}.exr') else np.load(f'{D}r/{k:04d}.npy').astype(np.float32); part=lambda k:[float(v) for v in open(f'{D}n/{k:04d}.txt').read().split()]
    def blend(o,n,box,f=8):
        H,W_=o.shape[:2]; x0,y0,x1,y1=box; X0,Y0,X1,Y1=int(np.ceil(x0*W_))+1,int(np.ceil(y0*H))+1,int(x1*W_)-1,int(y1*H)-1; X0,Y0=[-f if v<4 else v for v in (X0,Y0)]; X1=W_+f if X1>W_-5 else X1; Y1=H+f if Y1>H-5 else Y1; yy,xx=np.mgrid[0:H,0:W_].astype(np.float32); d=np.minimum(np.minimum(xx-X0,X1-xx),np.minimum(yy-Y0,Y1-yy)); m=np.clip(d/f,0,1)[...,None]; m=m*m*(3-2*m); return o*(1-m)+n*m
    for k in range(a,b):
        q=f'{D}rn/{k:04d}.npy'
        if os.path.exists(f'{D}n/{k:04d}.txt') and not os.path.exists(q): np.save(q,blend(old(k),ex(f'{D}n/{k:04d}.exr'),part(k)).astype(np.float16)); print('whole',k,flush=True)
    def mid(k):
        q=[f'{D}rn/{j:04d}.npy' for j in (k-1,k,k+1)]
        if os.path.exists(q[1]) or os.path.exists(f'{D}n/{k:04d}.txt') or not (os.path.exists(q[0]) and os.path.exists(q[2])): return 0
        t=[f'{D}rn/.{k}{c}.png' for c in 'abm']; [cv2.imwrite(x,(enc(np.load(y).astype(np.float32))+.5).astype(np.uint8)[...,::-1],[16,1]) for x,y in zip(t,(q[0],q[2]))]
        subprocess.run([T+'/rife-ncnn-vulkan','-0',t[0],'-1',t[1],'-o',t[2],'-s','0.5','-m',T+'/rife-v4.6','-g','-1','-j','1:1:1'],check=True,capture_output=True); np.save(q[1],dec(cv2.imread(t[2])[...,::-1]).astype(np.float16)); [os.remove(x) for x in t]; return 1   # the whole picture: a part alone leaves a box where the camera turns
    with ThreadPoolExecutor(int(os.environ.get('JOBS',2))) as p: print('made in between',sum(p.map(mid,range(a,b))))
