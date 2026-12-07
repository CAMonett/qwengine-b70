#!/usr/bin/env python3
"""Download Qwen4-35B-A3B checkpoints listed in runtime-manifest.json via scripts/hf-pull.

Offline-friendly by default: if a target checkpoint is already complete locally on disk
(all required config/tokenizer files and all safetensors shards present and non-empty),
it is skipped with zero network calls unless --force, --verify-only, or --list is passed.

Examples:
  ./scripts/download_model.py                       # stock + dflash2
  ./scripts/download_model.py --variant abliterated # abliterated + dflash2
  ./scripts/download_model.py --variant fp8         # fp8-abliterated + dflash2
  ./scripts/download_model.py --variant all         # stock + abliterated + fp8 + dflash2
  ./scripts/download_model.py --variant stock --no-dflash
  ./scripts/download_model.py --check-local         # offline local completeness check (exit 0/1)
  ./scripts/download_model.py --verify-only         # dry-run online size/completeness check
  ./scripts/download_model.py --force               # re-verify/pull via HF even if present
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runtime-manifest.json"
HF_PULL = ROOT / "scripts" / "hf-pull"

REQUIRED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/chat_template.jinja",
)


def resolve_local_candidates(key: str, spec: dict, models_root: Path, explicit_dir: Path | None) -> list[Path]:
    if explicit_dir is not None:
        return [explicit_dir.expanduser()]
    cands = [models_root / spec["directory"]]
    if key == "fp8":
        cands.extend(
            [
                models_root / "Qwen4-35B-A3B-FP8-Abliterated",
                Path.home() / "models" / "models" / "Qwen4-35B-A3B-FP8-Abliterated",
                models_root / "qwen4-35b-a3b-fp8",
                models_root / "Qwen4-35B-A3B-FP8",
                Path.home() / "models" / "models" / "Qwen4-35B-A3B-FP8",
            ]
        )
    return cands


def is_checkpoint_complete(key: str, directory: Path) -> tuple[bool, str]:
    if not directory.is_dir():
        return False, "directory missing"
    if key == "dflash2":
        cfg = directory / "config.json"
        if not cfg.is_file() or cfg.stat().st_size == 0:
            return False, "missing config.json"
        idx = directory / "model.safetensors.index.json"
        if idx.is_file():
            try:
                wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
            except Exception as exc:
                return False, f"invalid index json: {exc}"
            shards = sorted(set(wm.values()))
            if not shards:
                return False, "empty weight_map"
            for shard in shards:
                sp = directory / shard
                if not sp.is_file() or sp.stat().st_size == 0:
                    return False, f"missing shard {shard}"
            return True, f"{len(shards)} shard(s)"
        single = directory / "model.safetensors"
        if single.is_file() and single.stat().st_size > 0:
            return True, "model.safetensors"
        st_files = [p for p in directory.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0]
        if st_files:
            return True, f"{len(st_files)} safetensors file(s)"
        return False, "missing model.safetensors"

    for rel in REQUIRED_MODEL_FILES:
        fp = directory / rel
        if not fp.is_file() or fp.stat().st_size == 0:
            return False, f"missing {rel}"
    idx_path = directory / "model.safetensors.index.json"
    try:
        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
    except Exception as exc:
        return False, f"invalid model.safetensors.index.json: {exc}"
    shards = sorted(set(wm.values()))
    if not shards:
        return False, "empty weight_map"
    missing_shards = [s for s in shards if not (directory / s).is_file() or (directory / s).stat().st_size == 0]
    if missing_shards:
        return False, f"missing {len(missing_shards)}/{len(shards)} shard(s) (first: {missing_shards[0]})"
    return True, f"{len(shards)} shard(s)"


def find_complete_local(key: str, spec: dict, models_root: Path, explicit_dir: Path | None) -> tuple[Path | None, str]:
    cands = resolve_local_candidates(key, spec, models_root, explicit_dir)
    last_reason = "directory missing"
    for idx, cand in enumerate(cands):
        ok, detail = is_checkpoint_complete(key, cand)
        if ok:
            return cand, detail
        if idx == 0:
            last_reason = detail
    return None, last_reason


def main() -> int:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    variants = data["variants"]

    parser = argparse.ArgumentParser(
        description="Download Qwen4-35B-A3B checkpoints for qwengine-b70 (offline-safe when already present)."
    )
    parser.add_argument(
        "--variant",
        choices=("stock", "abliterated", "fp8", "both", "dflash2", "all"),
        default="stock",
        help="Which checkpoint variant to pull (default: stock; both=stock+abliterated)",
    )
    parser.add_argument(
        "--no-dflash",
        action="store_true",
        help="Skip pulling the companion DFlash2 drafter when pulling stock/abliterated/fp8",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Parent directory for checkpoints (default: $QWENGINE_MODELS_ROOT or ~/models/qwengine)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Exact destination directory (only valid for a single target)",
    )
    parser.add_argument(
        "--check-local",
        action="store_true",
        help="Offline check only: verify required files & shards exist locally (exit 0 if all complete, 1 otherwise)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Invoke hf-pull even if the checkpoint is already complete locally",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check remote vs local files without downloading (passes --dry-run to hf-pull)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List files and sizes in the selected repo(s) without downloading",
    )
    args = parser.parse_args()

    if args.variant == "all":
        keys = ["stock", "abliterated", "fp8"] + ([] if args.no_dflash else ["dflash2"])
    elif args.variant == "both":
        keys = ["stock", "abliterated"] + ([] if args.no_dflash else ["dflash2"])
    elif args.variant == "dflash2":
        keys = ["dflash2"]
    else:
        keys = [args.variant] + ([] if args.no_dflash else ["dflash2"])

    if args.model_dir and len(keys) > 1:
        print(
            "download_model.py: --model-dir can only be used for a single target "
            "(pass --no-dflash or --models-dir instead).",
            file=sys.stderr,
        )
        return 2

    models_root = (
        args.models_dir.expanduser()
        if args.models_dir is not None
        else Path(os.environ.get("QWENGINE_MODELS_ROOT", str(Path.home() / "models" / "qwengine"))).expanduser()
    )

    if args.check_local:
        all_ok = True
        for key in keys:
            spec = variants[key]
            found, detail = find_complete_local(key, spec, models_root, args.model_dir)
            if found is not None:
                print(f"  [complete] {spec['label']}: {found} ({detail})")
            else:
                expected = args.model_dir.expanduser() if args.model_dir else (models_root / spec["directory"])
                print(f"  [missing]  {spec['label']}: {expected} ({detail})")
                all_ok = False
        return 0 if all_ok else 1

    env = os.environ.copy()
    env["QWENGINE_MODELS_ROOT"] = str(models_root)

    for key in keys:
        spec = variants[key]
        if not (args.force or args.verify_only or args.list):
            found, detail = find_complete_local(key, spec, models_root, args.model_dir)
            if found is not None:
                print(
                    f"\n==> {spec['label']}: already present locally at {found} ({detail}); "
                    "skipping download (pass --force to re-verify online).",
                    flush=True,
                )
                continue

        cmd = [str(HF_PULL), spec["repo_id"]]
        if args.model_dir:
            cmd.append(str(args.model_dir.expanduser()))
        else:
            cmd.extend(["--qwengine", "--name", spec["directory"]])
        if args.verify_only:
            cmd.append("--dry-run")
        if args.list:
            cmd.append("--list")

        print(f"\n==> {spec['label']} ({spec['repo_id']})", flush=True)
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0:
            return res.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
