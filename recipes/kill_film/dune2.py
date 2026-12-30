"""The bullet of the eighth kill: evening dunes. The lens flies beside the bullet, on the beat (36) the bullet passes it and goes into the low sun
where the man stands; he is hit at 72 (beat 73) and falls. python dune2.py out_dir from to step [scale] [samples] [threads]   frame 0 = the shot (beat 71)"""
import sys,os,math,time,numpy as np; sys.path.insert(0,'projects/film02'); import bpy,figure
from dive import mesh,pchip,curves,fbm
from mathutils import Vector,Matrix,Quaternion
D=96.; N=90; SUN=np.array([-.026,1.,.088]); SUN/=np.linalg.norm(SUN); SR=.112; SPIN=float(os.environ.get('SPIN',188)); HIT=72
def ground(x,y):
    """dunes with sharp crests; a low corridor for the bullet, the last crest carries the man"""
    x,y=np.asarray(x,float),np.asarray(y,float); out=0.
    for L,A,an,ph in ((46,3.6,.42,.3),(27,1.5,-.35,1.9),(13,.45,.15,4.1)):
        c,s=math.cos(an),math.sin(an); u=(y*c+x*s)/L+ph+.35*np.sin((x*c-y*s)/L*1.3+ph*2)+.16*np.sin((x*c-y*s)/L*3.1+ph); f=u-np.floor(u); out=out+A*np.where(f<.70,(f/.70)**1.6,((1-f)/.30)**1.15)
    side=np.clip((np.abs(x)-1.5)/16.,0,1)**1.1; out=out*(.10+.90*side)*np.clip(1-(y-D+18)/30.,.0,1)-.35*(1-side)
    crest=2.7*np.exp(-np.maximum(D+1.2-y,0)**1.35/42.)*np.where(y>D+1.2,np.exp(-((y-D-1.2)/6.5)**1.4*1.0) if True else 1,1)*np.exp(-(np.abs(x+3)/34.)**2.2); far=np.where(y>D+30,2.2*np.sin(x/61.+y/90.)*np.sin(y/47.),0.)-np.clip((y-D-6)/40,0,1)*4.
    return out+crest+far
def g1(x,y): return float(ground(x,y))
HEAD=np.array([0.,D-.18,g1(0,D)+1.42]); P0=np.array([0.,2.,1.55])
def by(i): return float(pchip(np.array([-4,0,12,24,33,37,44,54,64,72,80,100],float),np.array([.6,2.0,8.6,16.2,23.2,28.0,42,64,84,D-.50,D+14,D+50],float),i))
def bul(i):
    y=by(i); u=(y-2.)/(HEAD[1]-2.); p=P0+(HEAD-P0)*u; p[2]+=.55*math.sin(math.pi*min(max(u,0),1))*.4; q=by(i+.5); u2=(q-2.)/(HEAD[1]-2.); p2=P0+(HEAD-P0)*u2; p2[2]+=.55*math.sin(math.pi*min(max(u2,0),1))*.4; d=p2-p; d/=np.linalg.norm(d); return p,d
def cy(i): return float(pchip(np.array([-4,0,12,24,31,36,41,48,58,66,72,80,92],float),np.array([3.35,4.25,9.95,17.0,21.85,26.4,31.2,39.6,55.0,69.2,78.6,82.4,84.0],float),i))
def cx(i): return float(pchip(np.array([-4,0,12,24,31,36,44,52,58,66,72,80,92],float),np.array([1.0,.95,.86,.79,.78,.88,1.75,2.45,2.25,1.30,.62,.42,.36],float),i))
def ease(a,b,x): x=min(max((x-a)/(b-a),0),1); return x*x*(3-2*x)
def lens(i): return math.exp(float(pchip(np.array([-4,0,20,33,40,52,64,72,80,92],float),np.log(np.array([1050,1020,960,800,840,1500,2300,2850,3000,3060],float)),i)))
def cam(i):
    b,_=bul(i); y=cy(i); x=cx(i); p=np.array([x,y,1.50+.10*ease(2,30,i)*(1-ease(34,60,i))+.22*ease(36,60,i)]); p[2]=max(p[2],g1(x,y)+.45)
    k=ease(42,60,i); t=b+np.array([0,.25,.0]); m=np.array([0.,D,g1(0,D)+1.05]); a=t-p; e=m-p; a=a/np.linalg.norm(a)*(1-k)+e/np.linalg.norm(e)*k; yaw=math.atan2(a[0],a[1]); pit=math.atan2(a[2],math.hypot(a[0],a[1])); f=lens(i)
    ox=-120*(1-ease(24,38,i))-60*ease(38,46,i)*(1-k); oy=40*(1-ease(30,40,i)); yaw-=math.atan(ox/f); pit+=math.atan(oy/(f*1.2273)); r=math.radians(-6*(1-ease(4,34,i))+5*ease(30,37,i)*(1-ease(40,62,i)))
    fw=np.array([math.sin(yaw)*math.cos(pit),math.cos(yaw)*math.cos(pit),math.sin(pit)]); rt=np.array([math.cos(yaw),-math.sin(yaw),0]); up=np.cross(rt,fw); rt,up=rt*math.cos(r)+up*math.sin(r),up*math.cos(r)-rt*math.sin(r); return p,np.stack([rt,up,-fw],1),f
def sand(name,col,bump=True):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; nt.nodes.remove(nt.nodes['Principled BSDF']); N=nt.nodes.new; L=nt.links.new; ge=N('ShaderNodeNewGeometry'); d=N('ShaderNodeBsdfDiffuse'); d.inputs[0].default_value=(*col,1); d.inputs[1].default_value=.6
    if bump:
        no=N('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=.22; no.inputs['Detail'].default_value=6; L(ge.outputs['Position'],no.inputs['Vector']); r=N('ShaderNodeValToRGB'); r.color_ramp.elements[0].position=.36; r.color_ramp.elements[1].position=.64; r.color_ramp.elements[0].color=(*[c*.80 for c in col],1); r.color_ramp.elements[1].color=(*[min(c*1.12,1) for c in col],1); L(no.outputs[0],r.inputs[0]); L(r.outputs[0],d.inputs[0])
        w=N('ShaderNodeTexWave'); w.wave_type='BANDS'; w.bands_direction='Y'; w.inputs['Scale'].default_value=1.15; w.inputs['Distortion'].default_value=5.5; w.inputs['Detail'].default_value=2; w.inputs['Detail Scale'].default_value=.55; L(ge.outputs['Position'],w.inputs['Vector']); b=N('ShaderNodeBump'); b.inputs['Strength'].default_value=.8; b.inputs['Distance'].default_value=.06; L(w.outputs[1],b.inputs['Height']); n2=N('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value=38; L(ge.outputs['Position'],n2.inputs['Vector']); b2=N('ShaderNodeBump'); b2.inputs['Strength'].default_value=.35; b2.inputs['Distance'].default_value=.01; L(n2.outputs[0],b2.inputs['Height']); L(b.outputs[0],b2.inputs['Normal']); L(b2.outputs[0],d.inputs['Normal'])
    lp=N('ShaderNodeLightPath'); mt=N('ShaderNodeMath'); mt.operation='MULTIPLY'; mt.inputs[1].default_value=-1/260.; L(lp.outputs['Ray Length'],mt.inputs[0]); ex=N('ShaderNodeMath'); ex.operation='EXPONENT'; L(mt.outputs[0],ex.inputs[0]); iv=N('ShaderNodeMath'); iv.operation='SUBTRACT'; iv.inputs[0].default_value=1.; L(ex.outputs[0],iv.inputs[1]); mc=N('ShaderNodeMath'); mc.operation='MULTIPLY'; L(iv.outputs[0],mc.inputs[0]); L(lp.outputs['Is Camera Ray'],mc.inputs[1])
    inc=N('ShaderNodeVectorMath'); inc.operation='DOT_PRODUCT'; L(ge.outputs['Incoming'],inc.inputs[0]); inc.inputs[1].default_value=tuple(-SUN); hz=N('ShaderNodeValToRGB'); e=hz.color_ramp.elements; e[0].position=0.; e[0].color=(.60,.42,.58,1); e[1].position=1.; e[1].color=(1.9,.92,.34,1); q=e.new(.55); q.color=(.86,.50,.46,1); mr=N('ShaderNodeMath'); mr.operation='MULTIPLY_ADD'; mr.inputs[1].default_value=.5; mr.inputs[2].default_value=.5; L(inc.outputs['Value'],mr.inputs[0]); L(mr.outputs[0],hz.inputs[0]); em=N('ShaderNodeEmission'); L(hz.outputs[0],em.inputs[0]); mx=N('ShaderNodeMixShader'); L(mc.outputs[0],mx.inputs[0]); gl=N('ShaderNodeBsdfAnisotropic') if False else N('ShaderNodeBsdfGlossy'); gl.inputs['Color'].default_value=(1.,.62,.34,1); gl.inputs['Roughness'].default_value=.52; fz=N('ShaderNodeFresnel'); fz.inputs[0].default_value=1.45; ms=N('ShaderNodeMixShader'); fm=N('ShaderNodeMath'); fm.operation='MULTIPLY_ADD'; fm.inputs[1].default_value=.75; fm.inputs[2].default_value=.02; L(fz.outputs[0],fm.inputs[0]); L(fm.outputs[0],ms.inputs[0]); L(d.outputs[0],ms.inputs[1]); L(gl.outputs[0],ms.inputs[2])
    if bump: L(b2.outputs[0],gl.inputs['Normal']); L(b2.outputs[0],fz.inputs['Normal'])
    L(ms.outputs[0],mx.inputs[1]); L(em.outputs[0],mx.inputs[2]); L(mx.outputs[0],nt.nodes['Material Output'].inputs[0]); return m
def gold(m):
    nt=m.node_tree; N=nt.nodes.new; L=nt.links.new; bs=nt.nodes['Principled BSDF']; bp=[n for n in nt.nodes if n.type=='BUMP'][0]; im=[n for n in nt.nodes if n.type=='TEX_IMAGE'][0]; bs.inputs['Roughness'].default_value=.14
    ge=N('ShaderNodeNewGeometry'); ng=N('ShaderNodeVectorMath'); ng.operation='SCALE'; ng.inputs[3].default_value=-1.; L(ge.outputs['Incoming'],ng.inputs[0]); rf=N('ShaderNodeVectorMath'); rf.operation='REFLECT'; L(ng.outputs[0],rf.inputs[0]); L(bp.outputs[0],rf.inputs[1]); sp=N('ShaderNodeSeparateXYZ'); L(rf.outputs[0],sp.inputs[0]); mr=N('ShaderNodeMath'); mr.operation='MULTIPLY_ADD'; mr.inputs[1].default_value=.5; mr.inputs[2].default_value=.5; L(sp.outputs[2],mr.inputs[0])
    r=N('ShaderNodeValToRGB'); P=[(0.,(.26,.11,.035)),(.22,(.50,.25,.08)),(.38,(1.0,.60,.22)),(.475,(2.0,1.42,.72)),(.505,(.20,.085,.03)),(.60,(.36,.18,.065)),(.72,(.98,.62,.25)),(.80,(2.1,1.65,1.0)),(.865,(.86,.53,.22)),(1.,(.30,.16,.09))]; e=r.color_ramp.elements; e[0].position,e[0].color=P[0][0],(*P[0][1],1); e[1].position,e[1].color=P[-1][0],(*P[-1][1],1)
    for q,c in P[1:-1]: a=e.new(q); a.color=(*c,1)
    L(mr.outputs[0],r.inputs[0]); d=N('ShaderNodeVectorMath'); d.operation='DOT_PRODUCT'; L(rf.outputs[0],d.inputs[0]); d.inputs[1].default_value=tuple(SUN); p=N('ShaderNodeMath'); p.operation='MAXIMUM'; p.inputs[1].default_value=0.; L(d.outputs['Value'],p.inputs[0]); pw=N('ShaderNodeMath'); pw.operation='POWER'; pw.inputs[1].default_value=26.; L(p.outputs[0],pw.inputs[0]); gl=N('ShaderNodeMix'); gl.data_type='RGBA'; gl.blend_type='ADD'; gl.inputs[0].default_value=1.; L(r.outputs[0],gl.inputs[6]); sc=N('ShaderNodeVectorMath'); sc.operation='SCALE'; sc.inputs[0].default_value=(2.6,1.7,.8); L(pw.outputs[0],sc.inputs[3]); L(sc.outputs[0],gl.inputs[7])
    en=N('ShaderNodeMix'); en.data_type='RGBA'; L(im.outputs['Color'],en.inputs[0]); L(gl.outputs[2],en.inputs[6]); en.inputs[7].default_value=(.045,.014,.008,1); em=N('ShaderNodeEmission'); L(en.outputs[2],em.inputs[0]); em.inputs[1].default_value=.86; mx=N('ShaderNodeMixShader'); mx.inputs[0].default_value=.84; L(bs.outputs[0],mx.inputs[1]); L(em.outputs[0],mx.inputs[2]); L(mx.outputs[0],nt.nodes['Material Output'].inputs[0])
def vapour():
    """a thin straight trail behind the bullet: soft edges, fades out with the way"""
    T=np.concatenate([np.linspace(0,1,9),np.geomspace(1.25,26,34)]); n=20; V=np.array([((.010+.0032*t)*math.cos(2*math.pi*j/n),-t,(.010+.0032*t)*math.sin(2*math.pi*j/n)) for t in T for j in range(n)]); F=np.array([(i*n+j,(i+1)*n+j,(i+1)*n+(j+1)%n,i*n+(j+1)%n) for i in range(len(T)-1) for j in range(n)]); o=mesh('trail',V,F,None,True); m=bpy.data.materials.new('trail'); m.use_nodes=True; nt=m.node_tree; N=nt.nodes.new; L=nt.links.new; nt.nodes.remove(nt.nodes['Principled BSDF']); tc=N('ShaderNodeTexCoord'); sx=N('ShaderNodeSeparateXYZ'); L(tc.outputs['Object'],sx.inputs[0]); a=N('ShaderNodeMath'); a.operation='MULTIPLY'; a.inputs[1].default_value=1/6.; [setattr(a.inputs[1],'default_value',v_) or a.inputs[1].keyframe_insert('default_value',frame=q_+10) for q_,v_ in ((-4,1/5.),(34,1/6.),(48,1/22.),(90,1/22.))]; L(sx.outputs[1],a.inputs[0]); x=N('ShaderNodeMath'); x.operation='EXPONENT'; L(a.outputs[0],x.inputs[0]); lw=N('ShaderNodeLayerWeight'); lw.inputs[0].default_value=.5; f=N('ShaderNodeMath'); f.operation='SUBTRACT'; f.inputs[0].default_value=1.; L(lw.outputs['Facing'],f.inputs[1]); p=N('ShaderNodeMath'); p.operation='POWER'; p.inputs[1].default_value=2.2; L(f.outputs[0],p.inputs[0]); y=N('ShaderNodeMath'); y.operation='MULTIPLY'; L(p.outputs[0],y.inputs[0]); L(x.outputs[0],y.inputs[1]); z=N('ShaderNodeMath'); z.operation='MULTIPLY'; z.inputs[1].default_value=.42; [setattr(z.inputs[1],'default_value',v_) or z.inputs[1].keyframe_insert('default_value',frame=q_+10) for q_,v_ in ((-4,.40),(36,.42),(46,.80),(90,.80))]; L(y.outputs[0],z.inputs[0]); e=N('ShaderNodeEmission'); e.inputs[0].default_value=(1.7,1.22,.82,1); t=N('ShaderNodeBsdfTransparent'); mx=N('ShaderNodeMixShader'); L(z.outputs[0],mx.inputs[0]); L(t.outputs[0],mx.inputs[1]); L(e.outputs[0],mx.inputs[2]); L(mx.outputs[0],nt.nodes['Material Output'].inputs[0]); o.data.materials.clear(); o.data.materials.append(m); o.visible_shadow=False; o.visible_glossy=False; o.visible_diffuse=False; return o
def build(samples=12,scale=.75,threads=2):
    bpy.ops.wm.read_factory_settings(use_empty=True); s=bpy.context.scene; s.render.engine='CYCLES'; c=s.cycles; c.samples=samples; c.use_adaptive_sampling=True; c.adaptive_threshold=.045; c.use_denoising=True; c.denoising_quality='FAST'; c.denoising_prefilter='FAST'; c.max_bounces=2; c.diffuse_bounces=1; c.glossy_bounces=2; c.use_light_tree=False; c.transmission_bounces=0; c.transparent_max_bounces=4; c.volume_bounces=0; c.caustics_reflective=c.caustics_refractive=False; s.render.threads_mode='FIXED'; s.render.threads=threads; s.render.use_persistent_data=True
    s.render.resolution_x=int(1920*scale); s.render.resolution_y=int(1080*scale); s.render.pixel_aspect_x=1.2273; s.render.pixel_aspect_y=1; s.render.fps=60; s.view_settings.view_transform='Raw'
    w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; nt=w.node_tree; N_=nt.nodes.new; L=nt.links.new; bg=nt.nodes['Background']; tc=N_('ShaderNodeTexCoord'); sp=N_('ShaderNodeSeparateXYZ'); L(tc.outputs['Generated'],sp.inputs[0]); nz=N_('ShaderNodeVectorMath'); nz.operation='NORMALIZE'; L(tc.outputs['Generated'],nz.inputs[0]); dt=N_('ShaderNodeVectorMath'); dt.operation='DOT_PRODUCT'; L(nz.outputs[0],dt.inputs[0]); dt.inputs[1].default_value=tuple(SUN)
    def ramp(src,P):
        r=N_('ShaderNodeValToRGB'); L(src,r.inputs[0]); e=r.color_ramp.elements; e[0].position,e[0].color=P[0][0],(*P[0][1],1); e[1].position,e[1].color=P[-1][0],(*P[-1][1],1)
        for q,col in P[1:-1]: a=e.new(q); a.color=(*col,1)
        return r.outputs[0]
    def mt(op,a,b=None,cc=None):
        n=N_('ShaderNodeMath'); n.operation=op
        for j,v in enumerate((a,b,cc)):
            if v is None: continue
            if hasattr(v,'links'): L(v,n.inputs[j])
            else: n.inputs[j].default_value=v
        return n.outputs[0]
    cold=ramp(sp.outputs[2],[(0.,(.78,.46,.52)),(.10,(.60,.42,.64)),(.38,(.22,.27,.66)),(1.,(.08,.13,.46))]); hot=ramp(sp.outputs[2],[(0.,(1.55,.66,.24)),(.12,(1.18,.60,.36)),(.40,(.55,.42,.60)),(1.,(.12,.16,.48))]); k=mt('MULTIPLY_ADD',dt.outputs['Value'],.5,.5); mx=N_('ShaderNodeMix'); mx.data_type='RGBA'; L(mt('POWER',mt('MAXIMUM',k,0.),3.),mx.inputs[0]); L(cold,mx.inputs[6]); L(hot,mx.inputs[7])
    ang=mt('ARCCOSINE',mt('MINIMUM',dt.outputs['Value'],.9999999)); s3=N_('ShaderNodeSeparateXYZ'); L(nz.outputs[0],s3.inputs[0]); el=mt('SUBTRACT',s3.outputs[2],float(SUN[2])); hx=mt('SUBTRACT',s3.outputs[0],float(SUN[0])); rr=mt('SQRT',mt('ADD',mt('MULTIPLY',hx,hx),mt('MULTIPLY',mt('MULTIPLY',el,el),1.2273**2))); fr=mt('GREATER_THAN',s3.outputs[1],0.); disc=mt('MULTIPLY',fr,mt('SUBTRACT',1.,mt('MINIMUM',mt('MAXIMUM',mt('MULTIPLY',mt('SUBTRACT',rr,SR),1/.0022),0.),1.))); hue=mt('MINIMUM',mt('MAXIMUM',mt('MULTIPLY_ADD',el,1/(2*SR)*1.2,.5),0.),1.); glow=mt('EXPONENT',mt('MULTIPLY',ang,-7.5)); glow2=mt('EXPONENT',mt('MULTIPLY',ang,-26.)); a1=N_('ShaderNodeMix'); a1.data_type='RGBA'; a1.blend_type='ADD'; a1.inputs[0].default_value=1.; L(mx.outputs[2],a1.inputs[6]); v=N_('ShaderNodeCombineXYZ'); L(mt('ADD',mt('MULTIPLY',glow,.75),mt('ADD',mt('MULTIPLY',glow2,1.1),mt('MULTIPLY',disc,1.15))),v.inputs[0]); L(mt('ADD',mt('MULTIPLY',glow,.33),mt('ADD',mt('MULTIPLY',glow2,.55),mt('MULTIPLY',disc,mt('MULTIPLY_ADD',hue,.52,.42)))),v.inputs[1]); L(mt('ADD',mt('MULTIPLY',glow,.10),mt('ADD',mt('MULTIPLY',glow2,.18),mt('MULTIPLY',disc,mt('MULTIPLY_ADD',hue,.62,.05)))),v.inputs[2]); L(v.outputs[0],a1.inputs[7]); L(a1.outputs[2],bg.inputs[0]); bg.inputs[1].default_value=1.
    lp=N_('ShaderNodeLightPath'); L(mt('MULTIPLY_ADD',lp.outputs['Is Camera Ray'],.35,.65),bg.inputs[1])
    l=bpy.data.lights.new('sun','SUN'); l.energy=4.6; l.angle=.03; l.color=(1.,.60,.30); o=bpy.data.objects.new('sun',l); q=-np.array([SUN[0],SUN[1],.135]); o.rotation_euler=Vector(q).to_track_quat('-Z','Y').to_euler(); s.collection.objects.link(o)
    X=np.concatenate([-np.geomspace(20,900,70)[::-1],np.linspace(-19.6,19.6,197),np.geomspace(20,900,70)]); Y=np.concatenate([-np.geomspace(4.2,700,80)[::-1],np.linspace(-4,D+12,460),np.geomspace(D+12.4,2400,80)]); gx,gy=np.meshgrid(X,Y); n=len(X); i=np.arange(len(Y)-1)[:,None]*n+np.arange(n-1)[None]; F=np.stack([i,i+1,i+n+1,i+n],-1).reshape(-1,4); mesh('land',np.stack([gx,gy,ground(gx,gy)],-1).reshape(-1,3),F,sand('sand',(.86,.46,.20)),True)
    def fall(t):
        """the man t frames after the hit: thrown back and to the side, the knees give way, the rifle goes up"""
        q=min(max(t/18.,0),1.35); h=1-math.exp(-t/3.2) if t>0 else 0.; V,z,(g,Ra)=figure.posed(low=.16+.13*h+.24*q,lean=9-36*h-16*q,side=26,head=-16*h,grip=(.10+.05*h,.24-.10*h,1.36+.10*h-.10*q),aim=30*h+22*q); rv,rf=figure.rifle(); A=np.concatenate([V,rv@Ra.T+g])*np.array([-1,-1,1.]); R=figure._ax((-.40,.92,0),-72*q**1.65) if q else np.eye(3); A=A@R.T; A[:,2]-=min(A[:,2].min(),0)*.8; return A
    e=figure.figure(bpy,low=.16,lean=9,side=26); e.location=(0,D,g1(0,D)-.03); e.shape_key_add(name='Basis',from_mix=False)
    for t in range(1,N-HIT+8):
        kb=e.shape_key_add(name=f'f{t}',from_mix=False); kb.data.foreach_set('co',fall(t).astype(np.float32).ravel()); kb.slider_max=1.
        for q,v_ in ((t-1,0.),(t,1.),(t+1,0.)): kb.value=v_; kb.keyframe_insert('value',frame=HIT+q+10)
    e.data.materials.clear(); dm=bpy.data.materials.new('dark'); dm.use_nodes=True; pb=dm.node_tree.nodes['Principled BSDF']; pb.inputs['Base Color'].default_value=(.030,.007,.010,1); pb.inputs['Roughness'].default_value=.75; pb.inputs['Specular IOR Level'].default_value=.15; e.data.materials.append(dm); e.data.polygons.foreach_set('material_index',[0]*len(e.data.polygons))
    b=figure.bullet(bpy,tex='projects/film02/tmp/bul/nick2.png'); b.rotation_mode='QUATERNION'; gold(b.data.materials[0]); cd=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',cd); s.collection.objects.link(co); s.camera=co; co.rotation_mode='QUATERNION'; cd.sensor_fit='HORIZONTAL'; cd.sensor_width=36; cd.clip_start=.03; cd.clip_end=40000; lq=None; S=.52
    tr=vapour(); tr.rotation_mode='QUATERNION'
    for i in range(-2,N+6):
        p,R,f=cam(i); co.matrix_world=Matrix([[*R[j],p[j]] for j in range(3)]+[[0,0,0,1]]); co.keyframe_insert('location',frame=i+10); q=co.rotation_quaternion.copy()
        if lq and q.dot(lq)<0: q.negate(); co.rotation_quaternion=q
        lq=q; co.keyframe_insert('rotation_quaternion',frame=i+10); cd.lens=36*f/1920; cd.keyframe_insert('lens',frame=i+10); P,d=bul(i); b.location=P; sz=.76*(1-.30*ease(40,62,i)); b.scale=(sz,)*3; b.keyframe_insert('scale',frame=i+10); b.rotation_quaternion=Vector(d).to_track_quat('Y','Z')@Quaternion((0,1,0),math.radians(SPIN-(i-36)*2.4)); b.keyframe_insert('location',frame=i+10); b.keyframe_insert('rotation_quaternion',frame=i+10); tr.location=P; tr.rotation_quaternion=Vector(d).to_track_quat('Y','Z'); g=min(max((P[1]-1.2)/26.,.02),1); tr.scale=(1,g,1); [tr.keyframe_insert(q_,frame=i+10) for q_ in ('location','rotation_quaternion','scale')]
    for q,v_ in ((-2,False),(HIT+1,False),(HIT+2,True)):
        for ob in (b,tr): ob.hide_render=v_; ob.keyframe_insert('hide_render',frame=q+10)
    for ob in (co,b,cd,tr,e.data.shape_keys):
        for fc in curves(ob):
            for kp in fc.keyframe_points: kp.interpolation='LINEAR'
    s.render.use_motion_blur=True; s.render.motion_blur_shutter=.5; return s,co,b
if __name__=='__main__':
    d,a,b,st=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); sc=float(sys.argv[5]) if len(sys.argv)>5 else .75; sm=int(sys.argv[6]) if len(sys.argv)>6 else 12; th=int(sys.argv[7]) if len(sys.argv)>7 else 2; os.makedirs(d,exist_ok=True); T=time.time(); s,co,o=build(sm,sc,th); print('built %.0fs'%(time.time()-T),flush=True); im=s.render.image_settings
    try: im.media_type='MULTI_LAYER_IMAGE'
    except Exception as x: print('media',x)
    im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'
    for k in range(a,b,st):
        p=f'{d}/{k:04d}.exr'
        if os.path.exists(p): continue
        s.frame_set(k+10); s.render.filepath=os.path.abspath(p); t=time.time(); bpy.ops.render.render(write_still=True); print('FRAME',k,'%.1fs'%(time.time()-t),flush=True)
