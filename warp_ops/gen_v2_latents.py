import sys, time, torch
sys.path.insert(0,'src'); sys.path.insert(0,'scripts')
from pathlib import Path
import run_e1_representations as e1, run_phase2_residual_reps as rr, run_phase2_dynamics_big2 as dy
dev=torch.device('cuda'); t0=time.time()
abs_vae,abs_ck=dy.load_frozen_vae(Path('artifacts/e1/spatial_vae_kl1e-4.pt'),dev); abs_tag=str(abs_ck.get('model_name','spatial_vae_kl1e-4'))
res_vae,res_ck=dy.load_frozen_vae(Path('artifacts/phase2_reps/resid_vae_8x8x16.pt'),dev); res_tag=str(res_ck.get('model_name','resid_vae_8x8x16'))
res_norm=dy.NormalizationStats.from_dict(res_ck['res_norm']); print('tags',abs_tag,res_tag,flush=True)
def res_lat(data_dir,split,n=None):
    d=dy.load_split(Path(data_dir),split); K=d['V'].shape[0]; K2=K if n is None else n; H,W=int(d['H']),int(d['W']); out=[]
    for i in range(0,K2,100):
        j=min(i+100,K2); dd={k:(v[i:j].to(dev) if torch.is_tensor(v) and v.dim()>0 and v.shape[0]==K else (v.to(dev) if torch.is_tensor(v) else v)) for k,v in d.items()}
        r,_,_=rr.compute_one_step_residuals(dd)
        try: rn=res_norm.normalize_grid(r)
        except Exception: rn=res_norm.normalize_grid(r.cpu())
        out.append(rn.reshape(-1,6,H,W).contiguous().cpu()); print(split,j,K2,time.time()-t0,flush=True)
    return torch.cat(out),K2,d['V'].shape[1]-1
def enc(rf,K,Tm1):
    mus=[]
    with torch.no_grad():
        for i0 in range(0,rf.shape[0],256):
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16): mus.append(res_vae.encode_mean(rf[i0:i0+256].to(dev)).float().cpu())
    return torch.cat(mus).reshape(K,Tm1,res_vae.latent_channels,8,8)
# sanity on v1: first 20 train traj vs cached
rf,K,T1=res_lat('data/cloth_v1','train',20); z=enc(rf,K,T1); zc=torch.load(f'artifacts/phase2_reps/res_latents_{res_tag}_train.pt',weights_only=False)[:20].float()
print('SANITY res v1 maxabs',(z-zc).abs().max().item(),'meanabs',(z-zc).abs().mean().item(),'cached std',zc.std().item(),flush=True)
e1d=Path('artifacts/e1_v2'); rrd=Path('artifacts/phase2_reps_v2'); e1d.mkdir(exist_ok=True); rrd.mkdir(exist_ok=True)
tmp=Path('warp_ops/tmp_e1_v1'); tmp.mkdir(exist_ok=True); nrm=dy.load_norm_stats(Path('data/cloth_v1'))
e1.cache_posterior_means(abs_vae,abs_tag,Path('data/cloth_v1'),nrm,dev,tmp)
za=torch.load(tmp/f'latents_{abs_tag}_train.pt',weights_only=False).float(); zac=torch.load(f'artifacts/e1/latents_{abs_tag}_train.pt',weights_only=False).float()
print('SANITY abs v1 shape',tuple(za.shape),tuple(zac.shape),'maxabs',(za-zac).abs().max().item(),'meanabs',(za-zac).abs().mean().item(),flush=True)
e1.cache_posterior_means(abs_vae,abs_tag,Path('data/cloth_v2'),dy.load_norm_stats(Path('data/cloth_v2')),dev,e1d)
rf,K,T1=res_lat('data/cloth_v2','train'); z=enc(rf,K,T1); torch.save(z,rrd/f'res_latents_{res_tag}_train.pt'); print('V2 res train',tuple(z.shape),z.dtype,time.time()-t0,flush=True)
print('ALLDONE',time.time()-t0,flush=True)
