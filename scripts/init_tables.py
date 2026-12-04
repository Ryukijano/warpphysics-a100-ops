"""Initialize canonical WarpPhysics comparison tables aligned with execution-first spec."""

import asyncio
import json
from pathlib import Path
import qualia


SCHEMAS = {
    "representations": {
        "title": "E1 and E5 cloth representation reconstruction and latent diagnostics",
        "columns": [
            {"name": "model_name", "type": "str", "nullable": False},
            {"name": "family", "type": "str", "nullable": False},
            {"name": "latent_dim", "type": "int", "nullable": False},
            {"name": "params", "type": "int", "nullable": False},
            {"name": "compression_ratio", "type": "float", "nullable": False},
            {"name": "split", "type": "str", "nullable": False},
            {"name": "regime_subset", "type": "str", "nullable": False},
            {"name": "pos_rmse_mm", "type": "float", "nullable": False},
            {"name": "p95_pos_err_mm", "type": "float", "nullable": False},
            {"name": "max_pos_err_mm", "type": "float", "nullable": False},
            {"name": "vel_rmse_mms", "type": "float", "nullable": True},
            {"name": "edge_strain_err", "type": "float", "nullable": False},
            {"name": "normal_err_deg", "type": "float", "nullable": False},
            {"name": "bc_viol_mm", "type": "float", "nullable": True},
            {"name": "penetration_rate_pct", "type": "float", "nullable": True},
            {"name": "max_penetration_mm", "type": "float", "nullable": True},
            {"name": "low_freq_rmse_mm", "type": "float", "nullable": True},
            {"name": "high_freq_rmse_mm", "type": "float", "nullable": True},
            {"name": "kl_div", "type": "float", "nullable": True},
            {"name": "active_units", "type": "int", "nullable": True},
            {"name": "encode_ms_p50", "type": "float", "nullable": True},
            {"name": "decode_ms_p50", "type": "float", "nullable": True},
            {"name": "peak_vram_mb", "type": "float", "nullable": True},
            {"name": "gpu_hours", "type": "float", "nullable": True},
            {"name": "seed", "type": "int", "nullable": False},
            {"name": "notes", "type": "str", "nullable": True},
        ],
    },
    "dynamics": {
        "title": "E2-E5 causal extrapolation, direct vs H1 residual dynamics",
        "columns": [
            {"name": "method", "type": "str", "nullable": False},
            {"name": "experiment", "type": "str", "nullable": False},
            {"name": "split", "type": "str", "nullable": False},
            {"name": "regime_subset", "type": "str", "nullable": False},
            {"name": "horizon", "type": "int", "nullable": False},
            {"name": "params", "type": "int", "nullable": False},
            {"name": "pos_rmse_mm", "type": "float", "nullable": False},
            {"name": "p95_pos_err_mm", "type": "float", "nullable": False},
            {"name": "max_pos_err_mm", "type": "float", "nullable": False},
            {"name": "vel_rmse_mms", "type": "float", "nullable": True},
            {"name": "edge_strain_err", "type": "float", "nullable": False},
            {"name": "normal_err_deg", "type": "float", "nullable": False},
            {"name": "bc_viol_mm", "type": "float", "nullable": True},
            {"name": "penetration_rate_pct", "type": "float", "nullable": True},
            {"name": "max_penetration_mm", "type": "float", "nullable": True},
            {"name": "constraint_residual", "type": "float", "nullable": True},
            {"name": "latency_ms_p50", "type": "float", "nullable": True},
            {"name": "latency_ms_p95", "type": "float", "nullable": True},
            {"name": "peak_vram_mb", "type": "float", "nullable": True},
            {"name": "gpu_hours", "type": "float", "nullable": True},
            {"name": "seed", "type": "int", "nullable": False},
        ],
    },
    "generative_flow": {
        "title": "E6 H3 conditional flow matching under full and partial observability",
        "columns": [
            {"name": "method", "type": "str", "nullable": False},
            {"name": "observability", "type": "str", "nullable": False},
            {"name": "nfe_steps", "type": "int", "nullable": False},
            {"name": "split", "type": "str", "nullable": False},
            {"name": "regime_subset", "type": "str", "nullable": False},
            {"name": "horizon", "type": "int", "nullable": False},
            {"name": "pos_rmse_mm", "type": "float", "nullable": False},
            {"name": "p95_pos_err_mm", "type": "float", "nullable": False},
            {"name": "best_of_k_rmse_mm", "type": "float", "nullable": True},
            {"name": "energy_score_mm", "type": "float", "nullable": True},
            {"name": "cov90_pct", "type": "float", "nullable": True},
            {"name": "sharpness_mm", "type": "float", "nullable": True},
            {"name": "edge_strain_err", "type": "float", "nullable": False},
            {"name": "penetration_rate_pct", "type": "float", "nullable": True},
            {"name": "max_penetration_mm", "type": "float", "nullable": True},
            {"name": "latency_ms_p50", "type": "float", "nullable": True},
            {"name": "latency_ms_p95", "type": "float", "nullable": True},
            {"name": "peak_vram_mb", "type": "float", "nullable": True},
            {"name": "seed", "type": "int", "nullable": False},
        ],
    },
    "adaptive_correction": {
        "title": "E7 H4 contact correction, adaptive risk fallback, and solver Pareto",
        "columns": [
            {"name": "method", "type": "str", "nullable": False},
            {"name": "mode", "type": "str", "nullable": False},
            {"name": "proj_iters", "type": "int", "nullable": False},
            {"name": "split", "type": "str", "nullable": False},
            {"name": "regime_subset", "type": "str", "nullable": False},
            {"name": "solver_call_rate_pct", "type": "float", "nullable": False},
            {"name": "pos_rmse_mm", "type": "float", "nullable": False},
            {"name": "p95_pos_err_mm", "type": "float", "nullable": False},
            {"name": "max_pos_err_mm", "type": "float", "nullable": False},
            {"name": "edge_strain_err", "type": "float", "nullable": True},
            {"name": "bc_viol_mm", "type": "float", "nullable": True},
            {"name": "penetration_rate_pct", "type": "float", "nullable": True},
            {"name": "max_penetration_mm", "type": "float", "nullable": True},
            {"name": "end_to_end_ms_p50", "type": "float", "nullable": False},
            {"name": "end_to_end_ms_p95", "type": "float", "nullable": True},
            {"name": "speedup_vs_auth", "type": "float", "nullable": True},
            {"name": "failure_auroc", "type": "float", "nullable": True},
            {"name": "seed", "type": "int", "nullable": False},
        ],
    },
}


async def main():
    out = {}
    for key, spec in SCHEMAS.items():
        tbl = await qualia.Table.create(title=spec["title"], columns=spec["columns"])
        out[key] = {
            "table_id": tbl.table_id,
            "title": spec["title"],
            "columns": spec["columns"],
        }
        print(f"Created table {key}: {tbl.table_id} ({spec['title']})")
    Path("configs").mkdir(parents=True, exist_ok=True)
    Path("configs/tables.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Updated configs/tables.json")


if __name__ == "__main__":
    asyncio.run(main())
