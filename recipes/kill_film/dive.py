"""The fall onto the car, white world. python dive.py out_dir from to step [scale] [samples]   frames are film frames (60 fps); 217 is the landing (first frame of the recording). Writes EXR: colour + depth."""
import sys,os,math,time,numpy as np; sys.path.insert(0,'projects/film02'); import bpy,car
from mathutils import Vector,Matrix
D='projects/film02/tmp/dive/'; FONT=os.environ.get('NICKFONT',''); LAND=217; V=34.; HEAD=57.5; CAM0=(1672.,-812.); CAMH=3.28; PITCH=-8.9; BACK=6.77; SIDE=.02; CARYAW=7.2   # car centre: BACK metres ahead of the lens, SIDE to the right
f_dir=np.array([math.sin(math.radians(HEAD)),math.cos(math.radians(HEAD))]); r_dir=np.array([f_dir[1],-f_dir[0]])
z=np.load(D+'site.npz'); Z=z['z']; CX,CY,HALF=float(z['CX']),float(z['CY']),int(z['HALF'])
def ground(x,y):
    c=np.clip(np.asarray(x)-CX+HALF-.5,0,2*HALF-1.01); r=np.clip(CY+HALF-np.asarray(y)-.5,0,2*HALF-1.01); i,j=r.astype(int),c.astype(int); u,v=c-j,r-i; return (Z[i,j]*(1-u)+Z[i,j+1]*u)*(1-v)+(Z[i+1,j]*(1-u)+Z[i+1,j+1]*u)*v
v_dir=np.array([math.sin(math.radians(HEAD+CARYAW*.8)),math.cos(math.radians(HEAD+CARYAW*.8))])
def carpos(k): return np.array(CAM0)+f_dir*BACK+r_dir*SIDE+v_dir*V*(k-LAND)/60
G0=float(ground(*(np.array(CAM0)+f_dir*8)))
KA=np.array([96,102,108,114,120,128,138,146,154,164,176,188,200,210,LAND],float)
ALT=np.array([1330,1150,660,250,122,88,76,69,57,41,25.5,14.2,7.3,4.3,CAMH]); BCK=np.array([90,70,30,6,2,3,6,10,14.5,18,18.5,16.2,11.9,8.6,BACK]); OFF=np.array([0,0,0,0,0,0,0,.6,2.4,5.2,8.6,11.0,12.5,12.8,12.7]); YAW=np.array([34,36,41,48,53,55.5,57,57.2,57.5,57.5,57.5,57.5,57.5,57.5,57.5])
def campath(k):
    """position and rotation (columns right, up, back) of the lens at film frame k; the lens looks at the car, lower and lower in the frame, until it sits where the game's own camera is"""
    if k>=LAND: a,b,p,y=CAMH,BACK,PITCH,HEAD
    else: a,b,o,y=[float(pchip(KA,q,k)) for q in (np.log(ALT),BCK,OFF,YAW)]; a=math.exp(a); p=o-math.degrees(math.atan2(a-.63,b))
    w=max(0,min(1,(k-150)/67)); c=carpos(k)-r_dir*SIDE*w; x,yy=c-f_dir*b; p,y=math.radians(p),math.radians(y); fw=np.array([math.sin(y)*math.cos(p),math.cos(y)*math.cos(p),math.sin(p)]); rt=np.array([math.cos(y),-math.sin(y),0]); up=np.cross(rt,fw); return np.array([x,yy,G0+a]),np.stack([rt,up,-fw],1)
def ring(k):
    """radius of the violet ring round the car: wide while the lens is high, tight near the ground, a wave from the landing on"""
    if k>=LAND: return 4.6*math.exp(4.9*(1-(1-min((k-LAND)/26,1))**1.35))
    a=campath(k)[0][2]-G0; return max(4.6,min(a*.125,60))*(1+.10*math.exp(-((k-109)/5.)**2)+.10*math.exp(-((k-145)/5.)**2))
def pchip(x,y,q):
    h=np.diff(x); d=np.diff(y)/h; m=np.zeros(len(x)); m[0],m[-1]=d[0],d[-1]
    for i in range(1,len(x)-1): m[i]=0 if d[i-1]*d[i]<=0 else (3*(h[i]+h[i-1]))/((2*h[i]+h[i-1])/d[i-1]+(h[i]+2*h[i-1])/d[i])
    i=int(np.clip(np.searchsorted(x,q)-1,0,len(x)-2)); t=(q-x[i])/h[i]; return (2*t**3-3*t*t+1)*y[i]+(t**3-2*t*t+t)*h[i]*m[i]+(-2*t**3+3*t*t)*y[i+1]+(t**3-t*t)*h[i]*m[i+1]
def mat(name,rgb,rough=.85,tex=False,spec=0):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; b=nt.nodes['Principled BSDF']
    if spec: b.inputs['Roughness'].default_value=rough; b.inputs['Specular IOR Level'].default_value=spec; b.inputs['Base Color'].default_value=(*rgb,1); return m
    nt.nodes.remove(b); d=nt.nodes.new('ShaderNodeBsdfDiffuse'); d.inputs[0].default_value=(*rgb,1); nt.links.new(d.outputs[0],nt.nodes['Material Output'].inputs[0])
    if tex:
        img=lambda f:(lambda n:(setattr(n,'image',bpy.data.images.load(os.path.abspath(D+f))),setattr(n.image.colorspace_settings,'name','Non-Color'),n)[2])(nt.nodes.new('ShaderNodeTexImage')); im=img('tex.png'); ln=img('lines.png'); dt=img('detail.png'); tc=nt.nodes.new('ShaderNodeNewGeometry'); vm=nt.nodes.new('ShaderNodeVectorMath'); vm.operation='SCALE'; vm.inputs[3].default_value=1/24.; nt.links.new(tc.outputs['Position'],vm.inputs[0]); nt.links.new(vm.outputs[0],dt.inputs[0])
        mx=nt.nodes.new('ShaderNodeMath'); mx.operation='MULTIPLY_ADD'; mx.inputs[1].default_value=.34; mx.inputs[2].default_value=-.17; nt.links.new(dt.outputs['Color'],mx.inputs[0]); ad=nt.nodes.new('ShaderNodeMath'); ad.operation='ADD'; nt.links.new(im.outputs['Color'],ad.inputs[0]); nt.links.new(mx.outputs[0],ad.inputs[1]); mu=nt.nodes.new('ShaderNodeMix'); mu.data_type='RGBA'; mu.inputs[6].default_value=(.36,.34,.47,1); mu.inputs[7].default_value=(.98,.97,.99,1); nt.links.new(ad.outputs[0],mu.inputs[0])
        op=nt.nodes.new('ShaderNodeMath'); op.operation='MULTIPLY'; nt.links.new(ln.outputs['Color'],op.inputs[0]); m2=nt.nodes.new('ShaderNodeMix'); m2.data_type='RGBA'; m2.inputs[7].default_value=(.30,.12,.62,1); nt.links.new(op.outputs[0],m2.inputs[0]); nt.links.new(mu.outputs[2],m2.inputs[6]); nt.links.new(m2.outputs[2],d.inputs[0])
        for k,v in ((90,.66),(104,.60),(121,.13),(150,.10),(176,0),(400,0)): op.inputs[1].default_value=v; op.inputs[1].keyframe_insert('default_value',frame=k)
    return m
def mesh(name,V,F,m,smooth=False,uv=None):
    V=np.asarray(V,np.float32); F=np.asarray(F,np.int32); me=bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); n=F.shape[1]; me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(0,F.size,n)); me.polygons.foreach_set('use_smooth',np.full(len(F),smooth))
    if uv is not None: u=me.uv_layers.new(name='uv'); u.data.foreach_set('uv',uv[F.ravel()].astype(np.float32).ravel())
    me.update(calc_edges=True); me.materials.append(m); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); return o
def terrain(m):
    """one sheet, fine where the car drives, coarse far away"""
    def axis(c,n0,s0,grow,lim):
        a=[0.];s=s0
        while a[-1]<lim: a.append(a[-1]+s); s=s0 if len(a)<n0 else s*grow
        a=np.array(a); return c+np.concatenate([-a[:0:-1],a])
    X=axis(1700,130,1.,1.022,1460); Y=axis(-790,110,1.,1.022,1460); X=X[(X>CX-HALF+2)&(X<CX+HALF-2)]; Y=Y[(Y>CY-HALF+2)&(Y<CY+HALF-2)]; gx,gy=np.meshgrid(X,Y); gz=ground(gx,gy); n=len(X); i=np.arange(len(Y)-1)[:,None]*n+np.arange(n-1)[None]; F=np.stack([i,i+1,i+n+1,i+n],-1).reshape(-1,4); P=np.stack([gx,gy,gz],-1).reshape(-1,3); uv=np.stack([(gx-CX+HALF)/(2*HALF),(gy-CY+HALF)/(2*HALF)],-1).reshape(-1,2); return mesh('land',P,F,m,True,uv)
def rot(a): a=math.radians(a); return np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
def shrubs(m,rng):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=1); o=bpy.context.object; V=np.array([v.co for v in o.data.vertices]); F=np.array([p.vertices[:] for p in o.data.polygons]); bpy.data.objects.remove(o); vs=[];fs=[];k=0; n=0
    while n<900:
        a,b=rng.uniform(-110,170),rng.normal(0,62)
        if abs(b)<6 or (-14<a<75 and -30<b<24) : continue
        x,y=np.array(CAM0)+f_dir*a+r_dir*b
        if ROAD(x,y): continue
        g=float(ground(x,y)); n+=1; s=rng.uniform(.25,1.0)*(1.6 if rng.random()<.12 else 1)
        for i in range(rng.integers(1,4)): q=V*(1+rng.normal(0,.10,(len(V),1)))*[s,s,s*.75]*rng.uniform(.6,1.1)+[x+rng.normal(0,.7)*s,y+rng.normal(0,.7)*s,g+s*.3]; vs.append(q); fs.append(F+k); k+=len(V)
    mesh('shrubs',np.concatenate(vs),np.concatenate(fs),m,True)
def ROAD(x,y):
    global _T
    if '_T' not in globals(): _T=np.asarray(bpy.data.images.load(os.path.abspath(D+'road.png')).pixels[:],np.float32).reshape(2*HALF,2*HALF,4)[...,0]
    return _T[int(np.clip(y-CY+HALF,0,2*HALF-1)),int(np.clip(x-CX+HALF,0,2*HALF-1))]>.3
def houses(mw,mr,md,rng):
    V=[];F=[];Vr=[];Fr=[];Vd=[];Fd=[]
    def box(L,x,y,l,w,an,z0,z1,V,F):
        c=np.array([[-l/2,-w/2],[l/2,-w/2],[l/2,w/2],[-l/2,w/2]])@rot(an).T+[x,y]; n=len(V); V+=[(*p,z0) for p in c]+[(*p,z1) for p in c]; F+=[(n,n+1,n+5,n+4),(n+1,n+2,n+6,n+5),(n+2,n+3,n+7,n+6),(n+3,n,n+4,n+7),(n+4,n+5,n+6,n+7),(n+3,n+2,n+1,n)]
    P0=np.array(CAM0); at=lambda fw,rt:P0+f_dir*fw+r_dir*rt; A=90-HEAD
    def seen(x,y): q=np.array([x,y])-P0; a,b=q@f_dir,q@r_dir; return -12<a<100 and -46<b<30
    for x,y,l,w,an,q in list(z['H'])+[(*at(62,-19.5),10.5,9.5,A+4,1.)]:
        red=(l,w)==(10.5,9.5)
        if seen(x,y) and not red: continue
        if w<l*.58 and l<26: w=min(l*.78,w*1.5)
        g=float(ground(x,y))-.6; big=l*w>260; hh=9.6 if red else (4.2 if big else 3.2 if l*w<70 else 5.6)+rng.uniform(-.3,.6)+.6; box(None,x,y,l,w,an,g,g+hh,V,F); e=.55; rh=(.9 if big else min(l,w)*.36); a=rot(an); r=l/2-w/2*(.85 if not big else .1); p=lambda u,v,h:(*(a@np.array([u,v])+[x,y]),g+hh+h); n=len(Vr); L,W=l/2+e,w/2+e
        Vr+=[p(-L,-W,-.12),p(L,-W,-.12),p(L,W,-.12),p(-L,W,-.12),p(-r,0,rh),p(r,0,rh)]; Fr+=[(n,n+1,n+5,n+4),(n+2,n+3,n+4,n+5),(n+1,n+2,n+5,n+5),(n+3,n,n+4,n+4),(n+3,n+2,n+1,n)]
        if abs(x-1720)<220 and abs(y+770)<200:                                 # windows
            for s,ln,wd,ro in ((1,l,w,0),(-1,l,w,0),(1,w,l,90),(-1,w,l,90)):
                m=max(int(ln/3.6),1)
                for fl in range(3 if red else 2 if hh>5 else 1):
                    for i in range(m): u=(i+.5)/m*ln-ln/2; c=rot(an+ro)@np.array([u,s*(wd/2+.01)])+[x,y]; box(None,c[0],c[1],1.1,.10,an+ro,g+1.4+fl*2.6,g+2.7+fl*2.6,Vd,Fd)
    for x,y,l,w,an,q in z['W']: g=float(ground(x,y)); box(None,x,y,l,min(w,.5),an,g-.4,g+1.3,V,F)
    def wall(fw,rt,l,w,h,turn=0): x,y=at(fw,rt); g=float(ground(x,y)); box(None,x,y,l,w,A+turn,g-.4,g+h,V,F)
    [wall(5.2+i*2.3,-7.7-i*.94,2.15,1.15,1.9+.12*(i%3),21) for i in range(6)]; wall(6.5,-10.4,5,1.6,1.3,21); wall(27.5,-19.,5.2,4.6,3.4,4)                                   # blocks beside the road, shed
    for i in range(9): wall(118+(i%2)*.15,-14+i*3.2,2.6 if i not in(3,4) else 1.5,.45,1.9 if i not in (3,4) else 1.1,90)   # the broken wall he stops at
    for k in range(9): wall(16.6+k*2.35,-11.4+k*1.72,.09,.09,2.1)                                                          # posts of the wire fence
    for k in range(15): wall(36+k*3,15.5+k*.35,.09,.09,2.0)
    x,y=at(37.5,-16.2); g=float(ground(x,y)); n=len(V)                                                                 # the eight-sided guard house, wider on top
    for rr,a0,a1 in ((3.5,-.5,3.3),(6.2,3.3,7.4)):
        n=len(V); V+=[(x+rr*math.cos((i+.5)*math.pi/4),y+rr*math.sin((i+.5)*math.pi/4),g+h) for h in (a0,a1) for i in range(8)]; F+=[(n+i,n+(i+1)%8,n+8+(i+1)%8,n+8+i) for i in range(8)]+[(n+8,n+9,n+10,n+11),(n+8,n+11,n+12,n+15),(n+12,n+13,n+14,n+15),(n+3,n+2,n+1,n),(n+7,n+4,n+3,n),(n+7,n+6,n+5,n+4)]
    def quad(F): return np.array([f if len(f)==4 else (*f,f[-1]) for f in F])
    a=mesh('walls',V,quad(F),mw); b=a.modifiers.new('b','BEVEL'); b.width=.06; b.segments=2; b.limit_method='ANGLE'
    import bmesh
    me=bpy.data.meshes.new('roofs'); me.from_pydata(Vr,[],[tuple(dict.fromkeys(f)) for f in Fr]); me.materials.append(mr); o=bpy.data.objects.new('roofs',me); bpy.context.scene.collection.objects.link(o); s=o.modifiers.new('t','SOLIDIFY'); s.thickness=.18; s.offset=1; mesh('windows',Vd,quad(Fd),md)
def trees(m,mt,rng):
    """soft paper trees on the slopes and between the houses"""
    ico=[];bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=1); o=bpy.context.object; V=np.array([v.co for v in o.data.vertices]); F=np.array([p.vertices[:] for p in o.data.polygons]); bpy.data.objects.remove(o)
    P=[]; H=z['H']; n=0
    while len(P)<2600:
        x,y=rng.uniform(CX-1100,CX+1200),rng.uniform(CY-500,CY+1300); g=float(ground(x,y)); s=abs(float(ground(x+6,y))-float(ground(x-6,y)))/12
        if g<6 or rng.random()>(.10+.9*min(s*2.2,1))*(1 if math.hypot(x-1720,y+770)>160 else .30): continue
        if np.min(np.hypot(H[:,0]-x,H[:,1]-y)-np.maximum(H[:,2],H[:,3])*.5)<3.5: continue
        q=np.array([x,y])-CAM0; a,b=q@f_dir,q@r_dir
        if -80<a<150 and abs(b)<17 or -12<a<100 and -46<b<30: continue
        P.append((x,y,g,rng.uniform(.7,1.35),rng.random()))
    P0=np.array(CAM0)
    for fw,rt,s in ((112,-11,1.9),(150,92,1.5),(158,102,1.4),(166,112,1.5),(120,-84,1.4),(112,-95,1.5),(128,-74,1.3),(140,-62,1.3)): x,y=P0+f_dir*fw+r_dir*rt; P.append((x,y,float(ground(x,y)),s,.9))
    vs=[];fs=[];k=0; tv=[];tf=[]
    for x,y,g,s,t in P:
        near=math.hypot(x-1720,y+770)<260; m0=(5 if near else 2) if t>.45 else (4 if near else 3)
        for i in range(m0):
            if t>.45: c=np.array([rng.normal(0,.75),rng.normal(0,.75),3.6+rng.uniform(-.5,1.5)])*s; r=np.array([1.75,1.75,1.45])*s*rng.uniform(.8,1.15)          # leafy
            else: u=i/m0; c=np.array([0,0,1.5+u*5.6])*s; r=np.array([1.75*(1-u*.72),1.75*(1-u*.72),1.35])*s                                                     # fir
            q=V*(1+rng.normal(0,.07,(len(V),1)))*r+c+[x,y,g]; vs.append(q); fs.append(F+k); k+=len(V)
        n=len(tv); tv+=[(x+.16*s*a,y+.16*s*b,g+h) for h in (-.4,3.2*s) for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))]; tf+=[(n+i,n+(i+1)%4,n+4+(i+1)%4,n+4+i) for i in range(4)]
    mesh('trees',np.concatenate(vs),np.concatenate(fs),m,True); mesh('trunks',tv,tf,mt)
def fbm(rng,p,size=60.,N=512):
    """soft cloud noise at points p, period 60 m, about -2..2"""
    f=np.hypot(*np.meshgrid(np.fft.fftfreq(N)*N,np.fft.fftfreq(N)*N)); x=np.fft.ifft2(np.fft.fft2(rng.standard_normal((N,N)))*np.where(f<4,0,1/np.maximum(f,1)**1.35)).real; x=(x-x.mean())/x.std(); q=(p/size*N).astype(int)%N; return x[q[:,1],q[:,0]]
def grass(m,rng,n=165000):
    """blades round the way of the car, thinner with distance; none on the road"""
    t=1-np.asarray(bpy.data.images.load(os.path.abspath(D+'road.png')).pixels[:],np.float32).reshape(2*HALF,2*HALF,4)[...,0]; N=n*4; a=rng.uniform(-95,150,N); w=rng.normal(0,1,N)*(9+np.abs(a-10)*.16); keep=rng.random(N)<np.clip(1.15-np.abs(a-18)/115,.10,1); a,w=a[keep],w[keep]; p=np.array(CAM0)+a[:,None]*f_dir+w[:,None]*r_dir; ok=t[np.clip((p[:,1]-CY+HALF).astype(int),0,2*HALF-1),np.clip((p[:,0]-CX+HALF).astype(int),0,2*HALF-1)]>.7; p=p[ok]; cl=fbm(rng,p); ok=rng.random(len(p))<np.clip(.72+.17*cl,.3,1); p,cl=p[ok][:n],cl[ok][:n]; n=len(p); print('blades',n); g=ground(p[:,0],p[:,1]); vs=[];fs=[]; T=3
    clump=.80+.16*np.clip(cl,-1.5,1.8)
    for j in range(T):
        an=rng.uniform(0,2*math.pi,n); h=rng.uniform(.18,.50,n)*clump; le=rng.uniform(.1,.6,n)*h; wd=rng.uniform(.016,.036,n); b=p+rng.normal(0,.10,(n,2)); d=np.stack([np.cos(an),np.sin(an)],1); s=np.stack([-d[:,1],d[:,0]],1)*wd[:,None]; v=np.stack([np.concatenate([b-s,g[:,None]-.02],1),np.concatenate([b+s,g[:,None]-.02],1),np.concatenate([b+d*le[:,None],(g+h)[:,None]],1)],1); vs.append(v.reshape(-1,3)); fs.append(np.arange(3*n).reshape(-1,3)+3*n*j)
    return mesh('grass',np.concatenate(vs),np.concatenate(fs),m)
def build(samples=24,scale=1.,threads=2,nick=True):
    bpy.ops.wm.read_factory_settings(use_empty=True); s=bpy.context.scene; s.render.engine='CYCLES'; c=s.cycles; c.samples=samples; c.use_adaptive_sampling=True; c.adaptive_threshold=.03; c.use_denoising=True; c.denoising_quality='FAST'; c.denoising_prefilter='FAST'; c.max_bounces=3; c.diffuse_bounces=2; c.glossy_bounces=2; c.use_light_tree=False; c.transmission_bounces=0; c.volume_bounces=0; c.caustics_reflective=c.caustics_refractive=False; s.render.threads_mode='FIXED'; s.render.threads=threads; s.render.use_persistent_data=True
    s.render.resolution_x=int(1920*scale); s.render.resolution_y=int(1080*scale); s.render.pixel_aspect_x=1.2273; s.render.pixel_aspect_y=1; s.render.fps=60; s.view_settings.view_transform='Raw'; rng=np.random.default_rng(5)
    w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; nt=w.node_tree; bg=nt.nodes['Background']; tc=nt.nodes.new('ShaderNodeTexCoord'); sp=nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(tc.outputs['Generated'],sp.inputs[0]); r=nt.nodes.new('ShaderNodeValToRGB'); nt.links.new(sp.outputs[2],r.inputs[0]); e=r.color_ramp.elements; e[0].position=0; e[0].color=(.95,.93,.98,1); e[1].position=.55; e[1].color=(.52,.60,.92,1); nt.links.new(r.outputs[0],bg.inputs[0]); lp=nt.nodes.new('ShaderNodeLightPath'); mu=nt.nodes.new('ShaderNodeMath'); mu.operation='MULTIPLY_ADD'; mu.inputs[1].default_value=.46; mu.inputs[2].default_value=.52; nt.links.new(lp.outputs[0],mu.inputs[0]); nt.links.new(mu.outputs[0],bg.inputs[1])
    l=bpy.data.lights.new('sun','SUN'); l.energy=2.75; l.angle=.045; l.color=(1,.955,.89); o=bpy.data.objects.new('sun',l); o.rotation_euler=Vector((.55,-.62,-.62)).to_track_quat('-Z','Y').to_euler(); s.collection.objects.link(o)
    land=terrain(mat('land',(1,1,1),.9,True)); sea=mat('sea',(.60,.66,.86),.16,False,.4); mesh('sea',[(CX-9000,CY-9000,.05),(CX+9000,CY-9000,.05),(CX+9000,CY+9000,.05),(CX-9000,CY+9000,.05)],[(0,1,2,3)],sea)
    wh=mat('white',(.88,.87,.90)); rf=mat('roof',(.95,.94,.97)); dk=mat('win',(.30,.30,.40)); houses(wh,rf,dk,rng); trees(mat('leaf',(.84,.83,.90)),mat('trunk',(.55,.52,.60)),rng); grass(mat('blade',(.86,.85,.92)),rng); shrubs(mat('shrub',(.80,.79,.88)),rng)
    e=car.build(bpy); nick and label(e)
    cd=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',cd); s.collection.objects.link(co); s.camera=co; cd.sensor_fit='HORIZONTAL'; cd.sensor_width=36; cd.lens=36*987/1920; cd.clip_start=.3; cd.clip_end=30000
    for k in range(90,LAND+45):
        p,R=campath(k); co.matrix_world=Matrix([[*R[i],p[i]] for i in range(3)]+[[0,0,0,1]]); co.keyframe_insert('location',frame=k); co.rotation_mode='QUATERNION'; q=co.rotation_quaternion
        co.keyframe_insert('rotation_quaternion',frame=k); x,y=carpos(k); e.location=(x,y,float(ground(x,y))+.02); a=f_dir*1.4; sl=(float(ground(x+a[0],y+a[1]))-float(ground(x-a[0],y-a[1])))/2.8; e.rotation_euler=(math.atan(sl)*.6,0,-math.radians(HEAD+CARYAW)); e.keyframe_insert('location',frame=k); e.keyframe_insert('rotation_euler',frame=k)
    for ob in (co,e):
        for fc in curves(ob):
            for kp in fc.keyframe_points: kp.interpolation='LINEAR'
    s.render.use_motion_blur=True; s.render.motion_blur_shutter=.55; vl=s.view_layers[0]; vl.use_pass_position=True; vl.use_pass_z=True; s.render.image_settings.file_format='OPEN_EXR_MULTILAYER' if hasattr(s.render.image_settings,'media_type') is False else s.render.image_settings.file_format
    return s,co,e
def curves(ob):
    a=ob.animation_data.action
    if hasattr(a,'fcurves'): return a.fcurves
    return [fc for l in a.layers for st in l.strips for cb in st.channelbags for fc in cb.fcurves]
def over(k,r):
    """how high a flat ring of radius r must float so that no bump of the ground hides it"""
    if k>=LAND: return .30
    c=carpos(k); a=np.linspace(0,2*math.pi,48); g=float(ground(*c)); m=max(float(ground(c[0]+q*r*np.cos(a),c[1]+q*r*np.sin(a)).max()) for q in (.6,.8,1.)); return .30+max(0,min(m-g,.16*r))
def label(e):
    """ring under the car and his name lying on the ground behind it, both move with the car"""
    def glow(n,rgb,st): m=bpy.data.materials.new(n); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(*rgb,1); b.inputs['Emission Color'].default_value=(*rgb,1); b.inputs['Emission Strength'].default_value=st; return m
    m=glow('ring',(.42,.07,.95),1.5)
    for r,t in ((1.,.017),): bpy.ops.mesh.primitive_torus_add(major_radius=r,minor_radius=t,major_segments=96,minor_segments=10,location=(0,0,.30)); o=bpy.context.object; o.data.materials.append(m); o.parent=e; o.name='ring'
    for k in range(90,LAND+45): q=ring(k); o.scale=(q,q,5.); o.location=(0,0,over(k,q)); o.keyframe_insert('scale',frame=k); o.keyframe_insert('location',frame=k)
    t=bpy.data.curves.new('nick','FONT'); t.body=os.environ.get('NICK','NICK'); t.font=bpy.data.fonts.load(FONT); t.align_x='CENTER'; t.align_y='TOP'; t.size=1.; t.extrude=.02; o=bpy.data.objects.new('nick',t); bpy.context.scene.collection.objects.link(o); m=bpy.data.materials.new('nk'); m.use_nodes=True; nt=m.node_tree; pb=nt.nodes['Principled BSDF']; tc=nt.nodes.new('ShaderNodeTexCoord'); sp=nt.nodes.new('ShaderNodeSeparateXYZ'); r=nt.nodes.new('ShaderNodeValToRGB'); nt.links.new(tc.outputs['Generated'],sp.inputs[0]); nt.links.new(sp.outputs[0],r.inputs[0]); q=r.color_ramp.elements; q[0].color=(.16,.05,.95,1); q[1].color=(.95,.06,.52,1); nt.links.new(r.outputs[0],pb.inputs['Base Color']); nt.links.new(r.outputs[0],pb.inputs['Emission Color']); pb.inputs['Emission Strength'].default_value=1.25; t.materials.append(m); o.parent=e
    for k in range(90,LAND+45): a=campath(k)[0][2]-G0; g=min(max(a*.105,1.5),40.); o.scale=(g,g,g); o.location=(0,-ring(min(k,LAND))-g*.28,over(k,ring(min(k,LAND))+g*1.2)+.1); o.keyframe_insert('scale',frame=k); o.keyframe_insert('location',frame=k)
if __name__=='__main__':
    d,a,b,st=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); sc=float(sys.argv[5]) if len(sys.argv)>5 else 1.; sm=int(sys.argv[6]) if len(sys.argv)>6 else 24; th=int(sys.argv[7]) if len(sys.argv)>7 else 2; os.makedirs(d,exist_ok=True); T=time.time(); s,co,e=build(sm,sc,th); print('built %.0fs'%(time.time()-T),flush=True); im=s.render.image_settings
    try: im.media_type='MULTI_LAYER_IMAGE'
    except Exception as x: print('media',x)
    im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'
    for k in range(a,b,st):
        p=f'{d}/{k:04d}.exr'
        if os.path.exists(p): continue
        s.frame_set(k); s.render.filepath=os.path.abspath(p); t=time.time(); bpy.ops.render.render(write_still=True); print('FRAME',k,'%.1fs'%(time.time()-t),flush=True)
