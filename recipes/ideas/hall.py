"""The hall of kills: a white gallery under a glass roof, every kill an oil painting in a gold frame.
python hall.py out.png [scale] [samples]"""
import sys,os,math,time,numpy as np; sys.path[:0]=['projects/film02','projects/ideas03']; import bpy
from mathutils import Vector,Matrix
from PIL import Image
T=os.path.abspath('projects/ideas03/tmp')+'/'; X=4.7; Y0,Y1=-6.,13.; Z=5.9
def mesh(n,V,F,m,uv=None,smooth=False):
    me=bpy.data.meshes.new(n); me.from_pydata([tuple(map(float,v)) for v in V],[],[tuple(map(int,f)) for f in F]); me.update(); o=bpy.data.objects.new(n,me); bpy.context.scene.collection.objects.link(o); me.materials.append(m)
    if uv is not None:
        l=me.uv_layers.new(name='uv'); i=0
        for p in me.polygons:
            for li in p.loop_indices: l.data[li].uv=uv[i]; i+=1
    if smooth: me.shade_smooth()
    return o
def box(n,a,b,m):
    x0,y0,z0=a; x1,y1,z1=b; V=[(x,y,z) for z in (z0,z1) for y in (y0,y1) for x in (x0,x1)]; return mesh(n,V,[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)],m)
def mat(n,rgb,rough=.6,metal=0.,spec=.5,bump=0.,scale=8.,coat=0.):
    m=bpy.data.materials.new(n); m.use_nodes=True; nt=m.node_tree; b=nt.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(*rgb,1); b.inputs['Roughness'].default_value=rough; b.inputs['Metallic'].default_value=metal; b.inputs['Specular IOR Level'].default_value=spec; b.inputs['Coat Weight'].default_value=coat; b.inputs['Coat Roughness'].default_value=.05
    if bump:
        N=nt.nodes.new; L=nt.links.new; no=N('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=scale; no.inputs['Detail'].default_value=8; tc=N('ShaderNodeTexCoord'); L(tc.outputs['Object'],no.inputs['Vector']); bp=N('ShaderNodeBump'); bp.inputs['Strength'].default_value=bump; bp.inputs['Distance'].default_value=.01; L(no.outputs[0],bp.inputs['Height']); L(bp.outputs[0],b.inputs['Normal'])
    return m
def canvas(n):
    m=mat('art_'+n,(1,1,1),.36,spec=.45); nt=m.node_tree; b=nt.nodes['Principled BSDF']; N=nt.nodes.new; L=nt.links.new; t=N('ShaderNodeTexImage'); t.image=bpy.data.images.load(T+n+'.png'); t.interpolation='Cubic'; L(t.outputs[0],b.inputs['Base Color']); h=N('ShaderNodeTexImage'); h.image=bpy.data.images.load(T+n+'_h.png'); h.image.colorspace_settings.name='Non-Color'; bp=N('ShaderNodeBump'); bp.inputs['Strength'].default_value=.55; bp.inputs['Distance'].default_value=.012; L(h.outputs[0],bp.inputs['Height']); L(bp.outputs[0],b.inputs['Normal']); L(t.outputs[0],b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value=.16; return m
PROF=[(0,.012),(.018,.05),(.045,.055),(.06,.045),(.085,.075),(.13,.13),(.17,.145),(.205,.125),(.225,.09),(.24,.085),(.25,0)]
def picture(n,M,w,h,gold,k=1.):
    """a painting w x h metres with a moulded frame; M puts it on the wall (x right, y up, z out of the wall)"""
    a,b=w/2,h/2; o=mesh('c_'+n,[(-a,-b,.02),(a,-b,.02),(a,b,.02),(-a,b,.02)],[(0,1,2,3)],canvas(n),uv=[(0,0),(1,0),(1,1),(0,1)]); o.matrix_world=M; V=[];F=[]
    for u,v in PROF:
        for sx,sy in ((-1,-1),(1,-1),(1,1),(-1,1)): V.append((sx*(a+u*k),sy*(b+u*k),v*k))
    for i in range(len(PROF)-1):
        for j in range(4): q=(j+1)%4; F.append((i*4+j,(i+1)*4+j,(i+1)*4+q,i*4+q))
    f=mesh('f_'+n,V,F,gold); f.matrix_world=M; return o
def wall(side,y,z): 
    if side=='L': return Matrix(((0,0,1,-X),(1,0,0,y),(0,1,0,z),(0,0,0,1)))                 # +z of the picture looks to +x
    if side=='R': return Matrix(((0,0,-1,X),(-1,0,0,y),(0,1,0,z),(0,0,0,1)))
    return Matrix(((1,0,0,0),(0,0,-1,Y1),(0,1,0,z),(0,0,0,1)))
def build(scale=1.,samples=64,threads=4):
    bpy.ops.wm.read_factory_settings(use_empty=True); s=bpy.context.scene; s.render.engine='CYCLES'; c=s.cycles; c.samples=samples; c.use_adaptive_sampling=True; c.adaptive_threshold=.02; c.use_denoising=True; c.max_bounces=7; c.diffuse_bounces=4; c.glossy_bounces=3; c.caustics_reflective=c.caustics_refractive=False; c.sample_clamp_indirect=6.; s.render.threads_mode='FIXED'; s.render.threads=threads; s.render.resolution_x=int(1920*scale); s.render.resolution_y=int(1080*scale); s.view_settings.view_transform='AgX'; s.view_settings.look='AgX - Medium High Contrast'; s.view_settings.exposure=float(os.environ.get('EV','0.35'))
    w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; bg=w.node_tree.nodes['Background']; bg.inputs[0].default_value=(.62,.78,1.,1); bg.inputs[1].default_value=2.6
    wh=mat('plaster',(.84,.832,.815),.85,spec=.2,bump=.10,scale=30); fl=mat('floor',(.50,.485,.465),.11,spec=.5,bump=.015,scale=1.2,coat=.35); gold=mat('gold',(.86,.56,.20),.27,metal=1.,bump=.22,scale=26); dark=mat('dark',(.035,.03,.028),.45); oak=mat('oak',(.42,.27,.15),.45,bump=.1,scale=12)
    nt=fl.node_tree; N=nt.nodes.new; L=nt.links.new; no=N('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=.9; no.inputs['Detail'].default_value=7; tc=N('ShaderNodeTexCoord'); L(tc.outputs['Object'],no.inputs['Vector']); r=N('ShaderNodeValToRGB'); r.color_ramp.elements[0].position=.32; r.color_ramp.elements[1].position=.7; r.color_ramp.elements[0].color=(.44,.425,.405,1); r.color_ramp.elements[1].color=(.60,.585,.56,1); L(no.outputs[0],r.inputs[0]); L(r.outputs[0],nt.nodes['Principled BSDF'].inputs['Base Color']); r2=N('ShaderNodeMapRange'); r2.inputs[3].default_value=.07; r2.inputs[4].default_value=.17; L(no.outputs[0],r2.inputs[0]); L(r2.outputs[0],nt.nodes['Principled BSDF'].inputs['Roughness'])
    mesh('floor',[(-X,Y0,0),(X,Y0,0),(X,Y1,0),(-X,Y1,0)],[(0,1,2,3)],fl)
    box('left',(-X-.3,Y0,.045),(-X,Y1,Z),wh); box('right',(X,Y0,.045),(X+.3,Y1,Z),wh); box('end',(-X-.3,Y1,.045),(X+.3,Y1+.3,Z+2),wh); box('back',(-X-.3,Y0-.3,0),(X+.3,Y0,Z),wh); [box('gap',a,b,dark) for a,b in (((-X-.3,Y0,0),(-X-.02,Y1,.045)),((X+.02,Y0,0),(X+.3,Y1,.045)),((-X,Y1+.02,0),(X,Y1+.3,.045)))]
    q=2.15; box('ceil_l',(-X-.3,Y0,Z),(-q,Y1,Z+.35),wh); box('ceil_r',(q,Y0,Z),(X+.3,Y1,Z+.35),wh); box('cb',(-q,Y0,Z),(q,Y0+1.4,Z+.35),wh); box('ce',(-q,Y1-1.1,Z),(q,Y1,Z+.35),wh)
    for y in np.arange(Y0+1.4,Y1-1.,1.62): box('beam',(-q,y-.05,Z+.02),(q,y+.05,Z+.62),wh)
    for x in (-q-.0,q-.1,-.05): box('rail',(x,Y0,Z+.30),(x+.1,Y1,Z+.62),wh)
    picture('p13',wall('E',0,3.02),7.1,4.0,gold,1.25)
    for n,sd,y in (('p1','L',4.55),('p3','R',4.55),('p0','L',9.65),('p8','R',9.65)): picture(n,wall(sd,y,2.62),4.05,2.28,gold,.92)
    for sd,y in (('L',4.55),('R',4.55),('L',9.65),('R',9.65)): sg=1 if sd=='R' else -1; yy=y+(-2.55 if sd=='R' else 2.55); box('card',(min(sg*X,sg*(X-.012)),yy-.11,1.35),(max(sg*X,sg*(X-.012)),yy+.11,1.50),mat('card',(.93,.93,.92),.6))
    # the bench
    box('seat',(-.95,5.4,.40),(.95,5.95,.47),dark); box('b1',(-.8,5.5,0),(-.72,5.85,.40),dark); box('b2',(.72,5.5,0),(.8,5.85,.40),dark)
    l=bpy.data.lights.new('sun','SUN'); l.energy=float(os.environ.get('SUN','5.2')); l.angle=.012; l.color=(1,.93,.83); o=bpy.data.objects.new('sun',l); o.rotation_euler=(-Vector((.62,-.36,.95))).to_track_quat('-Z','Y').to_euler(); s.collection.objects.link(o)
    cd=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',cd); s.collection.objects.link(co); s.camera=co; cd.lens=float(os.environ.get('LENS','25')); cd.clip_start=.05; p=Vector((.0,-4.4,1.72)); co.location=p; co.rotation_euler=(Vector((0.,Y1,2.35))-p).to_track_quat('-Z','Y').to_euler()
if __name__=='__main__':
    sc=float(sys.argv[2]) if len(sys.argv)>2 else 1.; build(sc,int(sys.argv[3]) if len(sys.argv)>3 else 64,int(os.environ.get('THR','4'))); s=bpy.context.scene; s.render.filepath=os.path.abspath(sys.argv[1]); s.render.image_settings.file_format='PNG'; t=time.time(); bpy.ops.render.render(write_still=True); print('%.1fs'%(time.time()-t))
