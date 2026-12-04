import torch, json, time, glob, shutil
from pathlib import Path
t0=time.time(); out=Path('data/cloth_v2'); fs=sorted(glob.glob('data/cloth_v2/shards/train_*.pt')); print(len(fs),'shards',flush=True)
parts=[torch.load(f,weights_only=False) for f in fs]; print('loaded',time.time()-t0,flush=True)
m={}
for k,v in parts[0].items():
    if torch.is_tensor(v): m[k]=torch.cat([q[k] for q in parts],dim=0)
    elif isinstance(v,list): m[k]=sum([q[k] for q in parts],[])
    else: m[k]=v
print({k:(tuple(v.shape) if torch.is_tensor(v) else type(v).__name__) for k,v in m.items()},flush=True)
torch.save(m,out/'train.pt'); print('saved',time.time()-t0,flush=True)
for f in ['val.pt','test_id.pt','test_ood.pt','test_res64.pt','norm_stats.json']: shutil.copy2(Path('data/cloth_v1')/f,out/f)
Json={'dataset':'WarpPhysics Procedural Cloth Corpus v2 (scaled train)','train_trajectories':2000,'frames_per_traj':180,'resolution':32,'train_base_seed':100000,'copied_byte_identical_from_v1':['val.pt','test_id.pt','test_ood.pt','test_res64.pt','norm_stats.json'],'script':'scripts/gen_scaled_v2.py','merge':'warp_ops/merge_v2.py','generation_seconds_from_gen_log':887.8}
(out/'manifest.json').write_text(json.dumps(Json,indent=2)); print('DONE',time.time()-t0,flush=True)
