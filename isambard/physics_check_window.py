"""Per-vertex one-frame solver defect along one test window, for figures (HANDOFF item 4).

Uses the definitions of isambard/physics_check.py: for each step h of the on-policy rollout, the solver is
restarted from the model's state at h-1 (the true state at h=1) and advanced one frame; the per-vertex defect
is |solver next - model next| in mm (pinned vertices are 0). Also stores the teacher-forced per-vertex defect
(one model step from the true history) and the floor (solver from the true state against the data).

Writes one .pt (tensors only) that isambard/render_physics_check.py turns into a GIF.

  python isambard/physics_check_window.py --run-dir runs/<run> --split test_id --traj 25 --t0 40 \
      --stages D3_ded_resid_tf_1step,D3_ded_resid_tf_4step_rec_noise --out <file.pt> --wp-root /projects/u6xn/warpphysics
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

import physics_check as pc
from physics_check import big2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--traj", type=int, required=True)
    ap.add_argument("--t0", type=int, required=True)
    ap.add_argument("--stages", required=True, help="comma-separated stage tags (selected weights)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wp-root", required=True)
    a = ap.parse_args()

    run_dir = Path(a.run_dir).resolve()
    L = pc.parse_launch(run_dir)
    root = Path(a.wp_root)
    data_dir = root / L["data_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    abs_norm = pc.load_norm_stats(data_dir)
    abs_vae, _ = big2.load_frozen_vae(root / L["abs_vae_ckpt"], device)
    res_vae, res_ckpt = big2.load_frozen_vae(root / L["res_vae_ckpt"], device)
    res_ch = int(res_ckpt["latent_channels"])
    res_norm = pc.NormalizationStats.from_dict(res_ckpt["res_norm"])

    data = pc.load_split(data_dir, a.split)
    k, t0, H = a.traj, a.t0, pc.MAX_H
    data = big2.subset_split(data, [k])  # trajectory k becomes index 0
    wins = [(0, t0)]
    kts = [(0, t) for t in range(t0, t0 + H)]
    tp = pc.build_traj_physics(data, 0)
    V, Vd = data["V"][0].float(), data["Vdot"][0].float()
    free = tp["free"]

    # Floor: solver from the true state at every t (also the teacher-forced reference).
    S_true_V = torch.stack([pc.solver_step_batch(tp, V[t:t + 1], Vd[t:t + 1], t)[0][0] for t in range(t0, t0 + H)])

    def per_vertex(a_, b_):
        e = torch.linalg.norm(a_ - b_, dim=-1) * 1000.0
        return torch.where(free.view(1, -1), e, torch.zeros_like(e))

    out = {
        "gt_V": V[t0:t0 + H + 1].clone(),
        "collider": data["collider"][0, t0:t0 + H + 1].clone(),
        "floor_vertex_mm": per_vertex(S_true_V, V[t0 + 1:t0 + H + 1]),
        "pinned_mask": tp["pinned"].clone(),
    }
    for tag in a.stages.split(","):
        model, _ = pc.load_model(L["arch"], run_dir / f"{tag}_s{L['seed']}.pt", L["model_config"], res_ch,
                                 L["seed"], tag, False, device)
        p = pc.predict_split(L["arch"], model, abs_vae, res_vae, data, abs_norm, res_norm, device, wins, kts)
        opV, opVd = p["op_V"][0], p["op_Vd"][0]  # (H, N, 3): states at t0+1 .. t0+H
        srcV = torch.cat([V[t0:t0 + 1], opV[:-1]])
        srcVd = torch.cat([Vd[t0:t0 + 1], opVd[:-1]])
        S_op = torch.stack([pc.solver_step_batch(tp, srcV[h:h + 1], srcVd[h:h + 1], t0 + h)[0][0] for h in range(H)])
        out[f"{tag}|V"] = torch.cat([V[t0:t0 + 1], opV])
        out[f"{tag}|op_vertex_mm"] = per_vertex(S_op, opV)
        out[f"{tag}|tf_vertex_mm"] = per_vertex(S_true_V, p["tf_V"])
        del model
    out["meta_split"] = torch.tensor([0 if a.split == "test_id" else 1])
    out["meta_traj_t0"] = torch.tensor([k, t0])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{a.out}.tmp{os.getpid()}"
    torch.save(out, tmp)
    os.replace(tmp, a.out)  # atomic: an interrupted run never leaves a truncated file
    print("wrote", a.out, {kk: tuple(v.shape) for kk, v in out.items()})


if __name__ == "__main__":
    main()
