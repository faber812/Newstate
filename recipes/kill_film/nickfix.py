"""The nick on the white ground without its shadow (the shadow doubled the letters). Only the part of the picture with the nick is rendered again.
blender python: nickfix.py render from to step [threads]  -> tmp/dive/n/NNNN.exr (black outside the part) + NNNN.txt (the part)
lab python:     nickfix.py merge from to                  -> tmp/dive/wn/NNNN.npy, the whole picture with the clean nick; missing frames in between by RIFE"""
import sys,os,time; D='projects/film02/tmp/dive/'
if sys.argv[1]=='render':
    import bpy,numpy as np; from mathutils import Vector; from bpy_extras.object_utils import world_to_camera_view as wc
    sys.path.insert(0,'projects/film02'); import dive; from fall import ground
    a,b,st=map(int,sys.argv[2:5]); th=int(sys.argv[5]) if len(sys.argv)>5 else 2; s,co,e=dive.build(9,.75,th); o=bpy.data.objects['nick']; o.visible_shadow=False; os.makedirs(D+'n',exist_ok=True); im=s.render.image_settings; im.media_type='MULTI_LAYER_IMAGE'; im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'; s.view_layers[0].use_pass_position=False; s.view_layers[0].use_pass_z=False; L=Vector((.55,-.62,-.62)); s.render.use_border=True; s.render.use_crop_to_border=False
    for k in range(a,b,st):
        p=f'{D}n/{k:04d}.exr'
        if os.path.exists(p) or not (os.path.exists(f'{D}w/{k:04d}.exr') or os.path.exists(f'{D}wn/{k:04d}.npy')): continue
        P=[]
        for q in ((k-.3,k,k+.3) if os.path.exists(f'{D}w/{k:04d}.exr') else (k-1.2,k-.6,k,k+.6,k+1.2)):   # a guessed frame carries ghosts of its neighbours' letters
            s.frame_set(int(np.floor(q)),subframe=float(q-np.floor(q)))
            for c in o.bound_box:
                w=o.matrix_world@Vector(c); h=max(w.z-float(ground(w.x,w.y)),0)+.2; P+=[wc(s,co,w)]; P+=[wc(s,co,w+L*(h*j/.62)) for j in (1.,1.6)]
        P=np.array([[v.x,v.y] for v in P if v.z>0]); s.frame_set(k)
        if not len(P): continue
        x0,y0=P.min(0)-.022; x1,y1=P.max(0)+.022; x0,y0,x1,y1=[float(np.clip(v,0,1)) for v in (x0,y0,x1,y1)]
        if x1-x0<.004 or y1-y0<.004: print(k,'out of the picture',flush=True); open(p[:-3]+'txt','w').write('0 0 0 0'); continue
        s.render.border_min_x,s.render.border_min_y,s.render.border_max_x,s.render.border_max_y=x0,y0,x1,y1; s.render.filepath=os.path.abspath(p); t=time.time(); bpy.ops.render.render(write_still=True); open(p[:-3]+'txt','w').write(f'{x0} {1-y1} {x1} {1-y0}'); print('PART',k,'%.3f of the picture'%((x1-x0)*(y1-y0)),'%.1fs'%(time.time()-t),flush=True)
else:
    import numpy as np,cv2,OpenEXR,subprocess; from concurrent.futures import ThreadPoolExecutor
    sys.path[:0]=['projects/film02','.']; from fillin import enc,dec,T
    a,b=map(int,sys.argv[2:4]); os.makedirs(D+'wn',exist_ok=True); ex=lambda p:OpenEXR.File(p).channels()['ViewLayer.Combined'].pixels[...,:3].astype(np.float32)
    def whole(k):
        o=ex(f'{D}w/{k:04d}.exr') if os.path.exists(f'{D}w/{k:04d}.exr') else np.load(f'{D}wn/{k:04d}.npy').astype(np.float32); t=f'{D}n/{k:04d}.txt'
        if os.path.exists(t):
            x0,y0,x1,y1=map(float,open(t).read().split()); H,W=o.shape[:2]
            if x1>x0:
                n=ex(f'{D}n/{k:04d}.exr'); m=np.zeros((H,W),np.float32); f=10; X0,Y0,X1,Y1=int(np.ceil(x0*W))+1,int(np.ceil(y0*H))+1,int(x1*W)-1,int(y1*H)-1; X0,Y0=[-f if v<4 else v for v in (X0,Y0)]; X1=W+f if X1>W-5 else X1; Y1=H+f if Y1>H-5 else Y1; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); d=np.minimum(np.minimum(xx-X0,X1-xx),np.minimum(yy-Y0,Y1-yy)); m=np.clip(d/f,0,1)[...,None]; m=m*m*(3-2*m); o=o*(1-m)+n*m
        return o
    for k in range(a,b):
        q=f'{D}wn/{k:04d}.npy'
        if os.path.exists(f'{D}w/{k:04d}.exr') and os.path.exists(f'{D}n/{k:04d}.txt') and not os.path.exists(q): np.save(q,whole(k).astype(np.float16)); print('whole',k,flush=True)
        if not os.path.exists(f'{D}w/{k:04d}.exr') and os.path.exists(f'{D}n/{k:04d}.exr') and not os.path.exists(f'{D}n/{k:04d}.in') and os.path.exists(q): np.save(q,whole(k).astype(np.float16)); open(f'{D}n/{k:04d}.in','w'); print('real letters into',k,flush=True)
    def mid(k):
        q=[f'{D}wn/{j:04d}.npy' for j in (k-1,k,k+1)]
        if os.path.exists(q[1]) or os.path.exists(f'{D}w/{k:04d}.exr') or not (os.path.exists(q[0]) and os.path.exists(q[2])): return 0
        t=[f'{D}wn/.{k}{c}.png' for c in 'abm']; [cv2.imwrite(x,(enc(np.load(y).astype(np.float32))+.5).astype(np.uint8)[...,::-1],[16,1]) for x,y in zip(t,(q[0],q[2]))]
        subprocess.run([T+'/rife-ncnn-vulkan','-0',t[0],'-1',t[1],'-o',t[2],'-s','0.5','-m',T+'/rife-v4.6','-g','-1','-j','1:1:1'],check=True,capture_output=True); np.save(q[1],dec(cv2.imread(t[2])[...,::-1]).astype(np.float16)); [os.remove(x) for x in t]; return 1
    with ThreadPoolExecutor(int(os.environ.get('JOBS',2))) as p: print('made in between',sum(p.map(mid,range(a,b))))
