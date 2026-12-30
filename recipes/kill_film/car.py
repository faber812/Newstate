"""The creator's coupe as a clean model: lofted body, cabin, wing, wheels, lights. Nose looks along +y, wheels stand on z=0, about 4.5 x 1.96 x 1.2 m. build(bpy) -> parent empty."""
import math,numpy as np
CYAN=(.03,.50,.62);BLUE=(.10,.38,.78);GREEN=(.10,.62,.10);LILAC=(.42,.42,.86);ORANGE=(.80,.46,.14);BLACK=(.006,.007,.010)
def srf(bpy,name,V,F,mats,mi=None,smooth=True,sub=0,bevel=0,crease=None):
    m=bpy.data.meshes.new(name); m.from_pydata([tuple(map(float,v)) for v in V],[],[tuple(int(k) for k in f) for f in F]); m.update()
    for x in mats: m.materials.append(x)
    for i,p in enumerate(m.polygons): p.use_smooth=smooth; p.material_index=int(mi[i]) if mi is not None else 0
    o=bpy.data.objects.new(name,m); bpy.context.scene.collection.objects.link(o)
    if bevel: b=o.modifiers.new('b','BEVEL'); b.width=bevel; b.segments=3; b.limit_method='ANGLE'
    if sub: s=o.modifiers.new('s','SUBSURF'); s.levels=s.render_levels=sub
    return o
def paint(bpy,name,rgb,rough=.32,metal=.0,coat=.6,emit=None,strength=0):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(*rgb,1); b.inputs['Roughness'].default_value=rough; b.inputs['Metallic'].default_value=metal; b.inputs['Coat Weight'].default_value=coat; b.inputs['Coat Roughness'].default_value=.06
    if emit: b.inputs['Emission Color'].default_value=(*emit,1); b.inputs['Emission Strength'].default_value=strength
    return m
def body_paint(bpy):
    """holo paint: turquoise on top, green on the flanks, lilac and orange on the shoulders, by place on the body"""
    m=bpy.data.materials.new('holo'); m.use_nodes=True; nt=m.node_tree; b=nt.nodes['Principled BSDF']; a=nt.nodes.new('ShaderNodeVertexColor'); a.layer_name='c'
    def mt(op,x,y=None):
        n=nt.nodes.new('ShaderNodeMath'); n.operation=op
        for i,v in enumerate((x,y)):
            if v is None: continue
            if hasattr(v,'links'): nt.links.new(v,n.inputs[i])
            else: n.inputs[i].default_value=v
        return n.outputs[0]
    tc=nt.nodes.new('ShaderNodeTexCoord'); sp=nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(tc.outputs['Object'],sp.inputs[0]); X,Y,Z=sp.outputs; d=mt('MAXIMUM',mt('SUBTRACT',mt('ABSOLUTE',mt('SUBTRACT',mt('ABSOLUTE',X),.325)),.155),mt('SUBTRACT',mt('ABSOLUTE',mt('ADD',Y,.13)),.31)); up=mt('GREATER_THAN',Z,1.0); inn=mt('MULTIPLY',mt('LESS_THAN',d,0.),up); rim=mt('MULTIPLY',mt('LESS_THAN',mt('ABSOLUTE',d),.011),up)      # two panels on the roof with a thin dark outline
    def mix(f,c0,rgb): n=nt.nodes.new('ShaderNodeMix'); n.data_type='RGBA'; nt.links.new(f,n.inputs[0]); nt.links.new(c0,n.inputs[6]); n.inputs[7].default_value=(*rgb,1); return n.outputs[2]
    nt.links.new(mix(rim,mix(inn,a.outputs['Color'],(.13,.36,.78)),(.01,.01,.015)),b.inputs['Base Color']); b.inputs['Roughness'].default_value=.30; b.inputs['Coat Weight'].default_value=.7; b.inputs['Coat Roughness'].default_value=.05; b.inputs['Metallic'].default_value=.15; return m
def tone(x,y,z):
    """colour of the paint at a point"""
    ax=abs(x); mix=lambda a,b,t:tuple(p*(1-t)+q*t for p,q in zip(a,b)); st=lambda a,b,v:min(max((v-a)/(b-a),0),1)
    c=CYAN
    if y<.1:                                                                # behind the doors: pillars green, shoulders lilac with an orange rim
        s=st(.50,.62,ax); c=mix(c,GREEN,s); s=st(.66,.74,ax)*st(.98,.86,ax)*st(-2.1,-1.7,y)*st(.05,-.35,y); c=mix(c,mix(LILAC,BLUE,st(-1.9,-.7,y)),s); s=st(.80,.88,ax)*st(1.0,.93,ax)*st(-.9,-.3,y); c=mix(c,ORANGE,s*.8); s=st(.90,.97,ax)*st(.78,.62,z); c=mix(c,GREEN,s)
    else: s=st(.55,.9,ax)*st(.4,1.4,y); c=mix(c,mix(ORANGE,GREEN,st(1.4,1.9,y)),s*.75); s=st(.35,.55,ax)*st(.62,.5,ax)*st(1.9,1.2,y); c=mix(c,LILAC,s*.6)
    return c
def build(bpy):
    P=body_paint(bpy); K=paint(bpy,'glass',BLACK,.22,0,0); K.node_tree.nodes['Principled BSDF'].inputs['Specular IOR Level'].default_value=.25; D=paint(bpy,'dark',(.012,.013,.017),.45,0,.2); T=paint(bpy,'tyre',(.010,.010,.011),.8,0,0); W=paint(bpy,'rim',(.05,.05,.06),.3,.8,.3); Rr=paint(bpy,'tail',(.5,.004,.01),.2,0,1,(1,.02,.03),6); Wh=paint(bpy,'mirror',(.75,.78,.85),.25,0,1); parts=[]
    # body: sections along y: half width low, half width high, floor, shoulder height, deck height in the middle
    Y=[(-2.22,.80,.74,.42,.80,.86),(-2.12,.92,.84,.30,.86,.93),(-1.70,.97,.88,.22,.92,.97),(-1.15,.98,.88,.20,.90,.96),(-.55,.95,.84,.20,.84,.92),(.10,.92,.80,.20,.80,.88),(.75,.94,.82,.20,.80,.84),(1.30,.97,.84,.22,.79,.78),(1.75,.95,.80,.24,.70,.68),(2.10,.86,.70,.26,.58,.56),(2.28,.70,.56,.30,.48,.47)]
    ring=lambda y,a,b,f,s,d:[(-a*.94,y,f),(-a,y,f+.10),(-a,y,(f+s)/2),(-a*.985,y,s-.09),(-b,y,s),(-b*.62,y,(s+d)/2+.012),(0,y,d),(b*.62,y,(s+d)/2+.012),(b,y,s),(a*.985,y,s-.09),(a,y,(f+s)/2),(a,y,f+.10),(a*.94,y,f)]
    V=[p for q in Y for p in ring(*q)]; n=13; F=[(i*n+j,i*n+j+1,(i+1)*n+j+1,(i+1)*n+j) for i in range(len(Y)-1) for j in range(n-1)]; F+=[tuple(range(n-1,-1,-1)),tuple(range((len(Y)-1)*n,len(Y)*n))]+[((i+1)*n,(i+1)*n+n-1,i*n+n-1,i*n) for i in range(len(Y)-1)]
    o=srf(bpy,'body',V,F,[P,D],[1 if (k==len(F)-len(Y)) or k>len(F)-len(Y)+1 else 0 for k in range(len(F))],sub=2); parts.append(o)
    # cabin: roof with pillars, glass set into it
    C=[(-1.72,.52,.80,.955),(-1.10,.60,.70,1.075),(-.55,.62,.68,1.185),(-.10,.60,.66,1.215),(.30,.56,.64,1.19),(.78,.50,.62,1.02),(1.22,.44,.60,.80)]
    V=[];
    for y,t,b,zt in C: zb=.80 if y>-1.4 else .86; V+=[(-b-.10,y,zb),(-(t+b)/2-.05,y,(zb+zt)/2),(-t,y,zt-.03),(-t*.55,y,zt+.012),(0,y,zt+.02),(t*.55,y,zt+.012),(t,y,zt-.03),((t+b)/2+.05,y,(zb+zt)/2),(b+.10,y,zb)]
    n=9; F=[(i*n+j,i*n+j+1,(i+1)*n+j+1,(i+1)*n+j) for i in range(len(C)-1) for j in range(n-1)]; F+=[tuple(range(n-1,-1,-1)),tuple(range((len(C)-1)*n,len(C)*n))]; o=srf(bpy,'cabin',V,F,[P],sub=2); parts.append(o); cab=o
    lift=lambda pts,h=.012:[(x,y,z+h) for x,y,z in pts]
    def strip(name,rows,mat,h=.012,sub=1,off=None):
        V=[p for r in rows for p in lift(r,h)]; n=len(rows[0]); F=[(i*n+j,i*n+j+1,(i+1)*n+j+1,(i+1)*n+j) for i in range(len(rows)-1) for j in range(n-1)]; o=srf(bpy,name,V,F,[mat],sub=sub if off is None else 0)
        if off is not None: d=o.modifiers.new('d','SUBSURF'); d.subdivision_type='SIMPLE'; d.levels=d.render_levels=5; w=o.modifiers.new('w','SHRINKWRAP'); w.target=cab; w.wrap_method='PROJECT'; w.use_project_z=True; w.use_negative_direction=True; w.use_positive_direction=True; w.offset=off
        s=o.modifiers.new('t','SOLIDIFY'); s.thickness=.02 if off is None else .012; s.offset=-1; parts.append(o); return o
    zt=lambda y:float(np.interp(y,[c[0] for c in C],[c[3] for c in C])); tw=lambda y:float(np.interp(y,[c[0] for c in C],[c[1] for c in C]))
    strip('rear',[[(tw(y)*k*w,y,zt(y)+.020*(1-abs(k))-.004) for k in (-1,-.5,0,.5,1)] for y,w in ((-1.72,.92),(-1.35,.80),(-1.0,.72),(-.66,.70))],K,.022)
    strip('front',[[(tw(y)*k*w,y,zt(y)+.018*(1-abs(k))-.004) for k in (-1,-.5,0,.5,1)] for y,w in ((.36,.92),(.60,.98),(.86,1.02),(1.14,1.05))],K,.020)
    for s in (-1,1):                                                         # side windows, roof panels, mirrors, tail lights, exhaust side
        V=[(s*.70,-.52,.93),(s*.735,.0,.90),(s*.72,.62,.88),(s*.645,.56,1.0),(s*.66,.18,1.13),(s*.665,-.22,1.15),(s*.68,-.50,1.08)]; o=srf(bpy,'side',[(x+s*.025,y,z) for x,y,z in V],[tuple(range(7)) if s>0 else tuple(range(6,-1,-1))],[K]); parts.append(o)
        o=srf(bpy,'arm',[(s*.80,.62,.86),(s*1.0,.60,.93),(s*1.0,.63,.95),(s*.80,.66,.88)],[(0,1,2,3)],[D]); m=o.modifiers.new('t','SOLIDIFY'); m.thickness=.02; parts.append(o)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12,location=(s*1.06,.62,.965)); o=bpy.context.object; o.scale=(.115,.075,.062); o.data.materials.append(Wh); [setattr(p,'use_smooth',True) for p in o.data.polygons]; parts.append(o)
        o=srf(bpy,'tail',[(s*.42,-2.232,.70),(s*.80,-2.19,.77),(s*.86,-2.12,.60),(s*.83,-2.16,.47),(s*.78,-2.20,.47),(s*.80,-2.18,.62),(s*.74,-2.215,.71),(s*.42,-2.24,.65)],[(0,1,6,7),(1,2,5,6),(2,3,4,5)],[Rr]); m=o.modifiers.new('t','SOLIDIFY'); m.thickness=.03; m.offset=0; parts.append(o)
        o=srf(bpy,'strut',[(s*.40,-1.93,.90),(s*.40,-2.12,.90),(s*.40,-2.20,1.115),(s*.40,-2.06,1.115)],[(0,1,2,3)],[D]); m=o.modifiers.new('t','SOLIDIFY'); m.thickness=.035; m.offset=0; parts.append(o)
        o=srf(bpy,'end',[(s*.93,-2.40,1.06),(s*.93,-1.98,1.08),(s*.93,-1.98,1.17),(s*.93,-2.40,1.18)],[(0,1,2,3)],[D]); m=o.modifiers.new('t','SOLIDIFY'); m.thickness=.022; m.offset=0; parts.append(o)
        for y in (-1.38,1.42):
            bpy.ops.mesh.primitive_cylinder_add(vertices=40,radius=.345,depth=.24,location=(s*.835,y,.345),rotation=(0,math.pi/2,0)); o=bpy.context.object; o.data.materials.append(T); b=o.modifiers.new('b','BEVEL'); b.width=.045; b.segments=4; [setattr(p,'use_smooth',True) for p in o.data.polygons]; parts.append(o)
            bpy.ops.mesh.primitive_cylinder_add(vertices=30,radius=.24,depth=.26,location=(s*.84,y,.345),rotation=(0,math.pi/2,0)); o=bpy.context.object; o.data.materials.append(W); parts.append(o)
    o=srf(bpy,'wing',[(x,y,z+.02*(1-(x/.95)**2)) for y,z in ((-2.40,1.135),(-2.28,1.150),(-2.10,1.140),(-2.00,1.115)) for x in np.linspace(-.94,.94,9)],[(i*9+j,i*9+j+1,(i+1)*9+j+1,(i+1)*9+j) for i in range(3) for j in range(8)],[P],sub=1); m=o.modifiers.new('t','SOLIDIFY'); m.thickness=.03; parts.append(o)
    for nm,V in (('back',[(-.80,-2.235,.62),(.80,-2.235,.62),(.76,-2.20,.30),(-.76,-2.20,.30)]),('diff',[(-.74,-2.27,.36),(.74,-2.27,.36),(.70,-2.02,.20),(-.70,-2.02,.20)]),('hood',[(-.20,1.30,.796),(.20,1.30,.796),(.13,2.02,.612),(-.13,2.02,.612)])):
        o=srf(bpy,nm,V,[(0,1,2,3)],[D]); m=o.modifiers.new('t','SOLIDIFY'); m.thickness=.03; m.offset=0; parts.append(o)
    for o in parts:                                                          # paint by place, after all shapes are known
        if P.name in [m.name for m in o.data.materials if m]:
            a=o.data.color_attributes.new('c','FLOAT_COLOR','POINT'); wing=o.name.startswith('wing'); pan=o.name.startswith('panel')
            for i,v in enumerate(o.data.vertices): c=(.02,.50,.66) if wing else (.16,.40,.80) if pan else tone(*v.co); a.data[i].color=(*c,1)
    e=bpy.data.objects.new('car',None); bpy.context.scene.collection.objects.link(e)
    for o in parts: o.parent=e
    return e
