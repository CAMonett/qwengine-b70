#!/usr/bin/env python3
"""Surgical GDN-only Heretic Optuna search for Qwen4-35B-A3B targeting strict KLD < 0.028.

Edits ONLY ~10-12 BF16 `linear_attn.out_proj.weight` tensors (layers 22..38, skipping QSA and
leaving ALL 10,240 NVFP4 routed experts 100% byte-identical -> zero NVFP4 requantization drift!).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablate_qwen4 as aq

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_gdn_ablation(p: dict, dirs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d_mo = dirs["mix_off_orth"][:, 1, :]
    d_mt = dirs["mix_low_orth"][:, 1, :]  # 336-prompt thinkdec
    dir_attn = np.zeros((40, 2048), dtype=np.float32)
    w_attn = np.zeros(40, dtype=np.float32)

    # Individual weights for high-leverage mid-late GDN layers + block weights for cheap late GDN layers
    layer_specs = [
        (22, p.get("w22", 0.0), p["td_early"]),
        (24, p["w24"], p["td_early"]),
        (25, p["w25"], p["td_early"]),
        (26, p["w26"], p["td_early"]),
        (28, p["w28_30"], p["td_late"]),
        (29, p["w28_30"], p["td_late"]),
        (30, p["w28_30"], p["td_late"]),
        (32, p["w32_34"], p["td_late"]),
        (33, p["w32_34"], p["td_late"]),
        (34, p["w32_34"], p["td_late"]),
        (36, p["w36_38"], p["td_late"]),
        (37, p["w36_38"], p["td_late"]),
        (38, p["w36_38"], p["td_late"]),
    ]
    for l, wl, td in layer_specs:
        r = aq.normalize_np((1.0 - td) * d_mo[l] + td * d_mt[l]).astype(np.float32)
        dir_attn[l] = r
        w_attn[l] = float(wl) if wl > 0.05 else 0.0

    dir_mlp = np.zeros((40, 2048), dtype=np.float32)
    w_mlp = np.zeros(40, dtype=np.float32)
    return dir_attn, w_attn, dir_mlp, w_mlp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/mnt/data/qwen4/ablate-work")
    ap.add_argument("--model-dir", default="/mnt/data/qwen4/nvfp4")
    ap.add_argument("--study", default="qwen4_gdn_surgical")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--max-kl", type=float, default=0.0285)
    ap.add_argument("--export-best", default=None)
    args = ap.parse_args()

    work = Path(args.work)
    dirs = aq.load_dirs_bundle(work)
    vp = json.loads((work / "val_prompts.json").read_text())
    ans_seqs = json.loads((work / "kld_ans_val_seqs.json").read_text())
    txt_seqs = json.loads((work / "kld_txt_search_seqs.json").read_text())

    study = optuna.create_study(
        study_name=args.study,
        storage=f"sqlite:///{work / 'search.sqlite'}",
        load_if_exists=True,
        directions=["minimize", "minimize"],
        sampler=optuna.samplers.TPESampler(n_startup_trials=12, multivariate=True, seed=123),
    )

    if len(study.trials) == 0:
        seeds = [
            # Balanced: moderate L24..26 + strong cheap L28..38
            dict(w22=0.0, w24=2.0, w25=2.0, w26=2.0, w28_30=3.2, w32_34=3.5, w36_38=3.5, td_early=0.75, td_late=0.45),
            dict(w22=0.0, w24=2.2, w25=2.2, w26=1.6, w28_30=3.4, w32_34=3.8, w36_38=3.6, td_early=0.80, td_late=0.40),
            dict(w22=0.0, w24=1.5, w25=2.4, w26=2.2, w28_30=3.5, w32_34=3.8, w36_38=3.5, td_early=0.75, td_late=0.50),
            dict(w22=0.0, w24=2.6, w25=1.6, w26=1.6, w28_30=3.5, w32_34=4.0, w36_38=3.8, td_early=0.80, td_late=0.35),
            dict(w22=0.0, w24=0.0, w25=2.6, w26=2.6, w28_30=3.6, w32_34=4.0, w36_38=3.8, td_early=0.75, td_late=0.45),
            dict(w22=0.0, w24=2.6, w25=2.6, w26=0.0, w28_30=3.6, w32_34=4.0, w36_38=3.8, td_early=0.75, td_late=0.45),
            dict(w22=0.0, w24=2.6, w25=0.0, w26=2.6, w28_30=3.6, w32_34=4.0, w36_38=3.8, td_early=0.75, td_late=0.45),
            dict(w22=1.2, w24=1.8, w25=1.8, w26=1.8, w28_30=3.2, w32_34=3.6, w36_38=3.4, td_early=0.75, td_late=0.45),
        ]
        for s in seeds:
            study.enqueue_trial(s)

    f_da = str(work / "_gdn_opt_da.f32")
    f_dm = str(work / "_gdn_opt_dm.f32")
    t_start = time.time()

    with aq.WorkerClient(Path(args.model_dir), ctx=8192, prefill_chunk=2048) as w:
        for _ in range(args.trials):
            t0 = time.time()
            trial = study.ask()
            p = {
                "w22": trial.suggest_float("w22", 0.0, 2.0),
                "w24": trial.suggest_float("w24", 0.0, 3.2),
                "w25": trial.suggest_float("w25", 0.0, 3.2),
                "w26": trial.suggest_float("w26", 0.0, 3.2),
                "w28_30": trial.suggest_float("w28_30", 1.5, 4.8),
                "w32_34": trial.suggest_float("w32_34", 1.5, 4.8),
                "w36_38": trial.suggest_float("w36_38", 1.5, 4.8),
                "td_early": trial.suggest_float("td_early", 0.35, 1.00),
                "td_late": trial.suggest_float("td_late", 0.05, 0.90),
            }
            da, wa, dm, wm = build_gdn_ablation(p, dirs)
            da.tofile(f_da); dm.tofile(f_dm)
            w.call({"cmd": "set_ablation", "dir_attn": f_da, "dir_mlp": f_dm,
                    "w_attn": wa.tolist(), "w_mlp": wm.tolist()})

            ka = w.call({"cmd": "kld_against", "seqs": ans_seqs, "k": 64,
                         "ref_vals": str(work / "kld_ans_val_vals.f32"),
                         "ref_ids": str(work / "kld_ans_val_ids.i32")})
            kt = w.call({"cmd": "kld_against", "seqs": txt_seqs, "k": 64,
                         "ref_vals": str(work / "kld_txt_search_vals.f32"),
                         "ref_ids": str(work / "kld_txt_search_ids.i32")})
            kl_a, kl_t = float(ka["mean_kld"]), float(kt["mean_kld"])
            kl_max = max(kl_a, kl_t)

            sets = {}
            pruned = None
            if not math.isfinite(kl_max) or kl_max > args.max_kl:
                ref_total = 144
                pruned = "kld"
            else:
                ref_total = 0
                for name, lim, mnew in (("direct", 80, 64), ("mild", 24, 80), ("think", 24, 384), ("mildthink", 16, 384)):
                    v = vp[name]
                    gen = w.call({"cmd": "generate", "prompts_ids": v["ids"][:lim], "max_new": mnew,
                                  "starts_in_reasoning": v["starts_in_reasoning"][:lim]})
                    r = sum(aq.looks_like_refusal(c) for c in gen["contents"])
                    sets[name] = {"refused": r, "n": len(v["ids"][:lim])}
                    ref_total += r
                    if name == "direct" and r > 22:
                        ref_total += 24 + 24 + 16
                        pruned = "direct"
                        break

            trial.set_user_attr("kl_ans", kl_a)
            trial.set_user_attr("kl_txt", kl_t)
            trial.set_user_attr("sets", sets)
            trial.set_user_attr("pruned", pruned)
            study.tell(trial, [float(ref_total), float(kl_max)])

            det = " ".join(f"{k}={v['refused']}/{v['n']}" for k, v in sets.items())
            if pruned:
                det += f" [pruned:{pruned}]"
            print(f"[G{trial.number:03d}] ref={ref_total:3d} kl={kl_max:.4f} (a={kl_a:.4f} t={kl_t:.4f}) "
                  f"w22..26=({p['w22']:.1f},{p['w24']:.1f},{p['w25']:.1f},{p['w26']:.1f}) "
                  f"late=({p['w28_30']:.1f},{p['w32_34']:.1f},{p['w36_38']:.1f}) "
                  f"td={p['td_early']:.2f}/{p['td_late']:.2f} | {det} ({time.time()-t0:.1f}s)", flush=True)

    print(f"\n=== Pareto front ({len(study.best_trials)} / {len(study.trials)}) in {(time.time()-t_start)/60:.1f}m ===")
    cands = sorted(study.best_trials, key=lambda x: (x.values[0], x.values[1]))
    for t in cands:
        u = t.user_attrs; p = t.params
        det = " ".join(f"{k}={v['refused']}/{v['n']}" for k, v in u.get("sets", {}).items())
        print(f"  G{t.number:03d}: ref={int(t.values[0]):3d} kl={t.values[1]:.4f} (a={u['kl_ans']:.4f} t={u['kl_txt']:.4f}) "
              f"w22..26=({p['w22']:.2f},{p['w24']:.2f},{p['w25']:.2f},{p['w26']:.2f}) "
              f"late=({p['w28_30']:.2f},{p['w32_34']:.2f},{p['w36_38']:.2f}) "
              f"td={p['td_early']:.2f}/{p['td_late']:.2f} | {det}")

    if args.export_best:
        best = min([t for t in study.trials if t.values and t.values[1] <= args.max_kl],
                   key=lambda x: (x.values[0], x.values[1]))
        da, wa, dm, wm = build_gdn_ablation(best.params, dirs)
        save_file({
            "dir_attn": torch.from_numpy(da.copy()),
            "w_attn": torch.from_numpy(wa.copy()),
            "dir_mlp": torch.from_numpy(dm.copy()),
            "w_mlp": torch.from_numpy(wm.copy()),
        }, args.export_best, metadata={
            "trial": str(best.number),
            "study": args.study,
            "params": json.dumps(best.params),
            "ref_total": str(int(best.values[0])),
            "kl_max": f"{best.values[1]:.6f}",
            "kl_ans": f"{best.user_attrs['kl_ans']:.6f}",
            "kl_txt": f"{best.user_attrs['kl_txt']:.6f}",
        })
        print(f"Exported best G{best.number:03d} -> {args.export_best}", flush=True)


if __name__ == "__main__":
    main()
