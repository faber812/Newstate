"""A part of the duel solved on its own from the features already there.  python sub.py out threads a0:a1 b0:b1 [minangle]"""
import sys,os,shutil,sqlite3,pycolmap,time,numpy as np
out,th=sys.argv[1],int(sys.argv[2]); a0,a1=map(int,sys.argv[3].split(':')); b0,b1=map(int,sys.argv[4].split(':')); D='projects/bad05/trk/duel'; E=f'projects/bad05/trk/{out}'; shutil.rmtree(E,ignore_errors=True); os.makedirs(E+'/rec'); t=time.time()
q=sqlite3.connect(D+'/db.db'); N=[n for (n,) in q.execute('select name from images')]; q.close(); sh=lambda n:int(n[2:7]); N=[n for n in N if (n[0]=='a' and a0<=sh(n)<=a1) or (n[0]=='b' and b0<=sh(n)<=b1)]; print(out,len(N),'pictures')
io=pycolmap.IncrementalPipelineOptions(); io.num_threads=th; io.ba_refine_principal_point=False; io.ba_refine_focal_length=False; io.ba_refine_extra_params=False; io.multiple_models=True; io.max_num_models=3; io.min_model_size=10; io.image_names=N
io.mapper.init_min_tri_angle=float(sys.argv[5]) if len(sys.argv)>5 else 4; io.mapper.abs_pose_min_num_inliers=20; io.mapper.abs_pose_min_inlier_ratio=.2; io.mapper.filter_max_reproj_error=2.5; io.triangulation.min_angle=1.
shutil.copy(D+'/db.db',E+'/db.db'); r=pycolmap.incremental_mapping(E+'/db.db',D+'/i',E+'/rec',io)
for i,q in r.items():
    n=sorted(x.name for x in q.images.values()); a=[x for x in n if x[0]=='a']; b=[x for x in n if x[0]=='b']; print('MODEL',i,'images',q.num_reg_images(),'mine',len(a),a[:1],a[-1:],'his',len(b),b[:1],b[-1:],'points',q.num_points3D(),'error %.2f'%q.compute_mean_reprojection_error())
print('DONE %.0fs'%(time.time()-t),flush=True)
