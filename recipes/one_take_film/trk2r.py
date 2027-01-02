"""solving for trk2.  python trk2r.py name threads"""
import sys,time,os,shutil,pycolmap,sqlite3,numpy as np
name,th=sys.argv[1],int(sys.argv[2]); D=f'projects/bad05/trk/{name}'; t=time.time()
q=sqlite3.connect(D+'/db.db'); nm=dict(q.execute('select image_id,name from images')); X=[]
for pid,rows in q.execute('select pair_id,rows from two_view_geometries'):
    j=pid%2147483647; i=(pid-j)//2147483647
    if nm[i][0]!=nm[j][0]: X.append((rows,nm[i],nm[j]))
X.sort(reverse=True); print('across',sum(x[0]>=15 for x in X),X[:30]); q.close()
shutil.rmtree(D+'/rec',ignore_errors=True); os.makedirs(D+'/rec')
io=pycolmap.IncrementalPipelineOptions(); io.num_threads=th; io.ba_refine_principal_point=False; io.ba_refine_focal_length=False; io.ba_refine_extra_params=False; io.multiple_models=True; io.max_num_models=6; io.min_model_size=10; io.mapper.init_min_tri_angle=3; io.mapper.abs_pose_min_num_inliers=15; io.mapper.abs_pose_min_inlier_ratio=.15
r=pycolmap.incremental_mapping(D+'/db.db',D+'/i',D+'/rec',io)
for i,q in r.items():
    n=sorted(x.name for x in q.images.values()); a=[x for x in n if x[0]=='a']; b=[x for x in n if x[0]=='b']
    print('MODEL',i,'images',q.num_reg_images(),'mine',len(a),a[:1],a[-1:],'his',len(b),b[:1],b[-1:],'points',q.num_points3D(),'error %.2f'%q.compute_mean_reprojection_error(),'cams',[(c.width,[round(float(p),1) for p in c.params]) for c in q.cameras.values()])
print('DONE %.0fs'%(time.time()-t),flush=True)
