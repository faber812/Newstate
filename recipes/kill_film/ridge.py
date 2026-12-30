"""The bullet of the third kill, white world: from the scope over 120 m of grass to the man on the ridge.
python ridge.py out_dir from to step [scale] [samples] [threads]   frame 0 = the shot (beat 28), 72 = the hit (beat 30). EXR, linear."""
import sys,os,math,time,numpy as np; sys.path.insert(0,'projects/film02'); import bpy,figure
from dive import mesh,pchip,curves,fbm
from mathutils import Vector,Matrix
D0=120.; EYE=5.2; F0=2850.; F1=1120.; END=87
def ground(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float); h=-.075*x+.22*np.sin(x*.11+y*.05)*np.sin(y*.071+.6)*np.clip((D0+6-y)/40,0,1)+.05*np.sin(x*.9+1.3*np.sin(y*.31))*np.sin(y*.77); e=np.maximum(y-(D0+1.6+.6*np.sin(x*.23)),0); h=h-.10*e**1.55; hill=26*np.exp(-((x+190)/70)**2-((y-330)/90)**2)+15*np.exp(-((x-260)/80)**2-((y-420)/70)**2); return np.maximum(h+hill*(y>150),-46.)
SPIN=150.; HEAD=np.array([-.02,D0-.16,float(ground(0,D0))+1.40])                                     # where the bullet goes
KI=np.array([0,4,10,18,28,38,48,57,64,69,72,88],float); DI=np.array([120,119,104,68,41,26,16.6,10.6,7.2,4.7,3.4,2.75])
def lens(i): u=min(max((i-3)/15.,0),1); u=u*u*(3-2*u); return math.exp(math.log(F0)*(1-u)+math.log(F1)*u)
def cam(i):
    """position, rotation (columns right, up, back), focal length in pixels"""
    d=math.exp(float(pchip(KI,np.log(DI),i))); u=min(1-(d-3.4)/(120-3.4),1.); q=min(1-(math.log(d/3.4)/math.log(120/3.4)),1.); y=D0-d; g=float(ground(0,y)); h=EYE*(1-u)**.8+1.18*(1-(1-u)**.8)+1.1*math.sin(math.pi*min(q*1.25,1))*(1-u)**.3*.55; x=-.35*math.sin(math.pi*q)+.34*q**3
    p=np.array([x,y,max(g,0)*0+h]); f=lens(i); w=min(max((i-3)/20.,0),1); w=w*w*(3-2*w)
    a=np.array([0,D0,.62+.55*q**2])-p; yaw=math.atan2(a[0],a[1]); pit=math.atan2(a[2],math.hypot(a[0],a[1]))
    ox,oy=(1002-960)*(1-w)+w*(-150-20*q),(553-540)*(1-w)+w*(-95+55*q)                   # where the man stands in the picture (from the middle)
    yaw-=math.atan(ox/f); pit+=math.atan(oy/(f*1.2273)); r=math.radians(3.5*math.sin(math.pi*min(q*1.1,1))); fw=np.array([math.sin(yaw)*math.cos(pit),math.cos(yaw)*math.cos(pit),math.sin(pit)]); rt=np.array([math.cos(yaw),-math.sin(yaw),0]); up=np.cross(rt,fw); rt,up=rt*math.cos(r)+up*math.sin(r),up*math.cos(r)-rt*math.sin(r); return p,np.stack([rt,up,-fw],1),f
def bul(i):
    """base of the bullet, direction, scale; it leaves from under the lens, keeps ahead of it and is in the head at 72"""
    p,R,f=cam(i); rt,up,fw=R[:,0],R[:,1],-R[:,2]; s=.52; a=min(max((i-5)/13.,0),1); a=1-(1-a)**2.2; u=min(max((i-56)/16.,0),1); u=u*u*(3-2*u); k=F1/f
    z=(.80+.42*a)*max(f/F1,1.); X=(250*(1-a)+235*a)/f*z; Y=-(560*(1-a)+215*a)/(f*1.2273)*z; q=p+fw*z+rt*X+up*Y; d=HEAD-q; d/=np.linalg.norm(d); tip=HEAD+d*.02; q=q*(1-u)+(tip-d*s)*u; d=HEAD-q; d/=np.linalg.norm(d)
    t=math.radians(17*(1-u)); c=np.cross([0,0,1.],d); c/=np.linalg.norm(c); e=d*math.cos(t)-c*(-math.sin(t)); e=e/np.linalg.norm(e); return q,e,s
PULSE=(18,36,54)
def pulse(i,p):
    t=i-p
    if t<0: return 0.,0.
    return 1.2+58*(t/26.)**1.25,max(0,1-t/26.)
COL=dict(land=(.50,.33,.075),sea=(.02,.17,.24),rock=(.30,.22,.13))
def paper(name,white,real,sock,rough=1.,tex=True):
    """white paper that shows its real colour while a wave runs over it; the wave's edge is gold"""
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; nt.nodes.remove(nt.nodes['Principled BSDF']); N=nt.nodes.new; L=nt.links.new; ge=N('ShaderNodeNewGeometry')
    def mt(op,a,b=None,c=None):
        n=N('ShaderNodeMath'); n.operation=op
        for j,v in enumerate((a,b,c)):
            if v is None: continue
            if hasattr(v,'links'): L(v,n.inputs[j])
            else: n.inputs[j].default_value=v
        return n.outputs[0]
    base=None
    if tex:
        no=N('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=.55; no.inputs['Detail'].default_value=5; L(ge.outputs['Position'],no.inputs['Vector']); r=N('ShaderNodeValToRGB'); r.color_ramp.elements[0].position=.36; r.color_ramp.elements[1].position=.60; r.color_ramp.elements[0].color=(*[c*.72 for c in white[:2]],white[2]*.82,1); r.color_ramp.elements[1].color=(*white,1); L(no.outputs[0],r.inputs[0]); base=r.outputs[0]; r2=N('ShaderNodeValToRGB'); r2.color_ramp.elements[0].position=.34; r2.color_ramp.elements[1].position=.64; r2.color_ramp.elements[0].color=(*[c*.55 for c in real],1); r2.color_ramp.elements[1].color=(*[min(c*1.25,1) for c in real],1); L(no.outputs[0],r2.inputs[0]); rc=r2.outputs[0]
    tot=None; edge=None
    for R in sock:
        vm=N('ShaderNodeVectorMath'); vm.operation='DISTANCE'; L(ge.outputs['Position'],vm.inputs[0]); cn=N('ShaderNodeCombineXYZ'); L(cn.outputs[0],vm.inputs[1]); d=vm.outputs['Value']; n2=N('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value=.35; L(ge.outputs['Position'],n2.inputs['Vector']); d=mt('MULTIPLY',d,mt('MULTIPLY_ADD',n2.outputs[0],.30,.85)); vr=N('ShaderNodeValue'); vs=N('ShaderNodeValue'); sock_nodes.append((vr,vs,R,cn)); x=mt('SUBTRACT',vr.outputs[0],d); ins=mt('GREATER_THAN',x,0.); band=mt('MULTIPLY',mt('MULTIPLY',ins,mt('EXPONENT',mt('DIVIDE',x,-8.))),vs.outputs[0]); e=mt('MULTIPLY',mt('EXPONENT',mt('MULTIPLY',mt('ABSOLUTE',mt('DIVIDE',x,mt('MULTIPLY_ADD',vr.outputs[0],.012,.10))),-1.)),vs.outputs[0]); tot=band if tot is None else mt('MAXIMUM',tot,band); edge=e if edge is None else mt('MAXIMUM',edge,e)
    d=N('ShaderNodeBsdfDiffuse'); mx=N('ShaderNodeMix'); mx.data_type='RGBA'; L(mt('MINIMUM',mt('MULTIPLY',tot,1.5),1.),mx.inputs[0])
    if tex: L(base,mx.inputs[6]); L(rc,mx.inputs[7])
    else: mx.inputs[6].default_value=(*white,1); mx.inputs[7].default_value=(*real,1)
    L(mx.outputs[2],d.inputs[0]); em=N('ShaderNodeEmission'); em.inputs[0].default_value=(1.,.55,.14,1); L(mt('MULTIPLY',edge,3.2),em.inputs[1]); ad=N('ShaderNodeAddShader'); L(d.outputs[0],ad.inputs[0]); L(em.outputs[0],ad.inputs[1]); L(ad.outputs[0],nt.nodes['Material Output'].inputs[0]); return m
sock_nodes=[]
def build(samples=9,scale=.75,threads=2):
    bpy.ops.wm.read_factory_settings(use_empty=True); s=bpy.context.scene; s.render.engine='CYCLES'; c=s.cycles; c.samples=samples; c.use_adaptive_sampling=True; c.adaptive_threshold=.03; c.use_denoising=True; c.denoising_quality='FAST'; c.denoising_prefilter='FAST'; c.max_bounces=3; c.diffuse_bounces=2; c.glossy_bounces=2; c.use_light_tree=False; c.transmission_bounces=0; c.volume_bounces=0; c.caustics_reflective=c.caustics_refractive=False; s.render.threads_mode='FIXED'; s.render.threads=threads; s.render.use_persistent_data=True
    s.render.resolution_x=int(1920*scale); s.render.resolution_y=int(1080*scale); s.render.pixel_aspect_x=1.2273; s.render.pixel_aspect_y=1; s.render.fps=60; s.view_settings.view_transform='Raw'; rng=np.random.default_rng(8)
    w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; nt=w.node_tree; N=nt.nodes.new; L=nt.links.new; bg=nt.nodes['Background']; tc=N('ShaderNodeTexCoord'); sp=N('ShaderNodeSeparateXYZ'); L(tc.outputs['Generated'],sp.inputs[0])
    def ramp(P):
        r=N('ShaderNodeValToRGB'); L(sp.outputs[2],r.inputs[0]); e=r.color_ramp.elements; e[0].position,e[0].color=P[0][0],(*P[0][1],1); e[1].position,e[1].color=P[-1][0],(*P[-1][1],1)
        for q,col in P[1:-1]: a=e.new(q); a.color=(*col,1)
        return r.outputs[0]
    L(ramp([(0,(.95,.93,.98)),(.55,(.52,.60,.92))]),bg.inputs[0]); lp=N('ShaderNodeLightPath'); mu=N('ShaderNodeMath'); mu.operation='MULTIPLY_ADD'; mu.inputs[1].default_value=.46; mu.inputs[2].default_value=.52; L(lp.outputs[0],mu.inputs[0]); L(mu.outputs[0],bg.inputs[1])
    g2=N('ShaderNodeBackground'); L(ramp([(0,(.10,.05,.16)),(.46,(.30,.20,.40)),(.52,(1.3,1.2,1.3)),(.75,(.55,.5,.7)),(1.,(1.,1.,1.))]),g2.inputs[0]); mx=N('ShaderNodeMixShader'); L(lp.outputs['Is Glossy Ray'],mx.inputs[0]); L(bg.outputs[0],mx.inputs[1]); L(g2.outputs[0],mx.inputs[2]); L(mx.outputs[0],nt.nodes['World Output'].inputs[0])
    l=bpy.data.lights.new('sun','SUN'); l.energy=2.75; l.angle=.045; l.color=(1,.955,.89); o=bpy.data.objects.new('sun',l); o.rotation_euler=Vector((.60,.45,-.60)).to_track_quat('-Z','Y').to_euler(); s.collection.objects.link(o)
    sock=PULSE; b0=lambda i:(lambda q:(float(q[0]),float(q[1]),float(ground(q[0],q[1]))))(bul(i)[0]); sock_nodes.clear()
    X=np.concatenate([-np.geomspace(14,420,46)[::-1],np.linspace(-13.5,13.5,55),np.geomspace(14,420,46)]); Y=np.concatenate([np.linspace(-6,108,115),np.linspace(108.4,130,64),np.geomspace(131,620,70)]); gx,gy=np.meshgrid(X,Y); n=len(X); i=np.arange(len(Y)-1)[:,None]*n+np.arange(n-1)[None]; F=np.stack([i,i+1,i+n+1,i+n],-1).reshape(-1,4); mesh('land',np.stack([gx,gy,ground(gx,gy)],-1).reshape(-1,3),F,paper('land',(.96,.95,.98),COL['land'],sock),True)
    mesh('sea',[(-9000,100,-45),(9000,100,-45),(9000,24000,-45),(-9000,24000,-45)],[(0,1,2,3)],paper('sea',(.66,.71,.88),COL['sea'],sock,tex=False))
    n=230000; y=np.concatenate([rng.uniform(1,D0+3,n//3),D0+2.5-np.abs(rng.normal(0,15,n-n//3))]); x=np.where(rng.random(n)<.72,rng.uniform(-15,15,n),rng.normal(0,15,n)); ok=(y>1)&(y<D0+3.5); x,y=x[ok],y[ok]; cl=fbm(rng,np.stack([x,y],1)); ok=rng.random(len(x))<np.clip(.70+.2*cl,.25,1); x,y,cl=x[ok],y[ok],cl[ok]; n=len(x); g=ground(x,y); vs=[];fs=[]
    for j in range(3):
        an=rng.uniform(0,2*math.pi,n); h=rng.uniform(.16,.46,n)*(.8+.16*np.clip(cl,-1.5,1.8)); le=rng.uniform(.1,.6,n)*h; wd=rng.uniform(.012,.030,n); b=np.stack([x,y],1)+rng.normal(0,.10,(n,2)); d=np.stack([np.cos(an),np.sin(an)],1); q=np.stack([-d[:,1],d[:,0]],1)*wd[:,None]; v=np.stack([np.concatenate([b-q,g[:,None]-.02],1),np.concatenate([b+q,g[:,None]-.02],1),np.concatenate([b+d*le[:,None],(g+h)[:,None]],1)],1); vs.append(v.reshape(-1,3)); fs.append(np.arange(3*n).reshape(-1,3)+3*n*j)
    mesh('grass',np.concatenate(vs),np.concatenate(fs),paper('blade',(.88,.87,.93),(.62,.44,.11),sock,tex=False))
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3,radius=1); o=bpy.context.object; V=np.array([v.co for v in o.data.vertices]); Fi=np.array([p.vertices[:] for p in o.data.polygons]); bpy.data.objects.remove(o); vs=[];fs=[];k=0
    for _ in range(90):
        a=rng.uniform(4,D0-6); b=rng.normal(0,1)*(5+rng.uniform(0,34)); b+=math.copysign(2.6,b); r=rng.uniform(.18,.75)*(2.2 if rng.random()<.10 and abs(b)>7 else 1); q=V*(1+.16*np.sin(V@rng.normal(0,2.4,3)+rng.uniform(0,6))[:,None]+.07*np.sin(V@rng.normal(0,6,3))[:,None])*[r,r*rng.uniform(.7,1.2),r*.62]+[b,a,float(ground(b,a))+r*.12]; vs.append(q); fs.append(Fi+k); k+=len(V)
    mesh('rocks',np.concatenate(vs),np.concatenate(fs),paper('rock',(.84,.82,.90),COL['rock'],sock,tex=False),True)
    e=figure.figure(bpy,low=.24,lean=13,side=30); e.location=(0,D0,float(ground(0,D0))-.03); l=bpy.data.lights.new('red','POINT'); l.energy=70; l.color=(1,.02,.08); l.shadow_soft_size=.6; o=bpy.data.objects.new('red',l); o.location=(.25,D0-1.0,float(ground(0,D0))+.75); s.collection.objects.link(o)
    b=figure.bullet(bpy); b.rotation_mode='QUATERNION'; cd=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',cd); s.collection.objects.link(co); s.camera=co; co.rotation_mode='QUATERNION'; cd.sensor_fit='HORIZONTAL'; cd.sensor_width=36; cd.clip_start=.05; cd.clip_end=40000; lq=None
    for ob in (e,b): ob.hide_render=False; ob.keyframe_insert('hide_render',frame=10); ob.hide_render=True; ob.keyframe_insert('hide_render',frame=10+74); [setattr(kp,'interpolation','CONSTANT') for fc in curves(ob) for kp in fc.keyframe_points]
    for v,k in ((70,60),(260,73),(0,82)): l.energy=v; l.keyframe_insert('energy',frame=10+k)
    for i in range(-2,END+4):
        p,R,f=cam(i); co.matrix_world=Matrix([[*R[j],p[j]] for j in range(3)]+[[0,0,0,1]]); co.keyframe_insert('location',frame=i+10); q=co.rotation_quaternion.copy()
        if lq and q.dot(lq)<0: q.negate(); co.rotation_quaternion=q
        lq=q; co.keyframe_insert('rotation_quaternion',frame=i+10); cd.lens=36*f/1920; cd.keyframe_insert('lens',frame=i+10); P,d,sc=bul(i); from mathutils import Quaternion; b.location=P; b.scale=(sc,)*3; b.rotation_quaternion=Vector(d).to_track_quat('Y','Z')@Quaternion((0,1,0),math.radians(SPIN-i*2.0)); b.keyframe_insert('location',frame=i+10); b.keyframe_insert('rotation_quaternion',frame=i+10)
        for vr,vs,pp,cn in sock_nodes:
                r,st=pulse(i,pp); B=b0(i)
                for j in range(3): cn.inputs[j].default_value=B[j]; cn.inputs[j].keyframe_insert('default_value',frame=i+10)
                vr.outputs[0].default_value=r; vs.outputs[0].default_value=st; vr.outputs[0].keyframe_insert('default_value',frame=i+10); vs.outputs[0].keyframe_insert('default_value',frame=i+10)
    for ob in (co,b,cd):
        for fc in curves(ob):
            if 'hide' in fc.data_path: continue
            for kp in fc.keyframe_points: kp.interpolation='LINEAR'
    s.render.use_motion_blur=True; s.render.motion_blur_shutter=.5; return s,co,b
if __name__=='__main__':
    d,a,b,st=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); sc=float(sys.argv[5]) if len(sys.argv)>5 else .75; sm=int(sys.argv[6]) if len(sys.argv)>6 else 9; th=int(sys.argv[7]) if len(sys.argv)>7 else 2; os.makedirs(d,exist_ok=True); T=time.time(); s,co,o=build(sm,sc,th); print('built %.0fs'%(time.time()-T),flush=True); im=s.render.image_settings
    try: im.media_type='MULTI_LAYER_IMAGE'
    except Exception as x: print('media',x)
    im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'
    for k in range(a,b,st):
        p=f'{d}/{k:04d}.exr'
        if os.path.exists(p): continue
        s.frame_set(k+10); s.render.filepath=os.path.abspath(p); t=time.time(); bpy.ops.render.render(write_still=True); print('FRAME',k,'%.1fs'%(time.time()-t),flush=True)
