#!/usr/bin/env python3
"""Build a 32,768-token draft-vocab.bin for Qwen4-35B-A3B MTP speculative drafting.

Qwen4 uses BPE where base token IDs are ordered by merge frequency rank, while special
control tokens (<|im_end|>, </think>, <tool_call>, etc.) live at 248044..248075.
Packing the 32 essential special tokens + the first 32,736 BPE rank tokens gives ~98-99%
token coverage for English/code/thinking while cutting MTP draft_head VRAM bandwidth 7.58x.
Speculative verification always runs the full 248,320-row lm_head, so outputs stay exact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DRAFT_VOCAB = 32768


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="/mnt/data/qwen4/nvfp4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mdir = Path(args.model_dir)
    tok_json = mdir / "tokenizer-compat" / "tokenizer.json"
    if not tok_json.exists():
        tok_json = mdir / "tokenizer.json"
    data = json.loads(tok_json.read_text())

    # Collect added special tokens (e.g. <|endoftext|>, <|im_end|>, <think>, </think>, <tool_call>...)
    specials = sorted({
        int(t["id"])
        for t in data.get("added_tokens", [])
        if 0 <= int(t["id"]) < 248320
    })
    vocab_ids = []
    seen = set()
    # Keep up to 64 special tokens first (Qwen4 has ~32)
    for sid in specials[:64]:
        if sid not in seen:
            vocab_ids.append(sid)
            seen.add(sid)

    # Fill remainder with lowest BPE rank token IDs (0, 1, 2, ... = highest frequency in Qwen4 BPE!)
    i = 0
    while len(vocab_ids) < DRAFT_VOCAB:
        if i not in seen:
            vocab_ids.append(i)
            seen.add(i)
        i += 1

    vocab_ids.sort()
    arr = np.array(vocab_ids, dtype=np.int32)
    assert arr.shape == (DRAFT_VOCAB,)
    assert len(set(arr.tolist())) == DRAFT_VOCAB
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out)
    print(f"Wrote {out} ({out.stat().st_size} bytes, {len(specials[:64])} specials + {DRAFT_VOCAB - len(specials[:64])} BPE top tokens)")


if __name__ == "__main__":
    main()
