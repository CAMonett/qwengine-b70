#!/usr/bin/env python3
"""Sequentially prewarm the 19.07 GiB FP8 PLE n-gram table into Linux page cache.

Reads model.safetensors.index.json and each shard's safetensors header to locate
the exact byte ranges of `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_*`,
then reads ONLY those ranges sequentially (skipping GPU weights and unused MTP weights).

Works with any Qwen4-35B-A3B safetensors layout (RadixArk 11-shard, Integral-Inference /
satellitedown 4-shard with model-fp8-mtp-ple.safetensors, etc.). Uses Python stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB sequential reads
MIN_AUTO_RAM_GIB = 36.0


def total_ram_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def find_ple_ranges(model_dir: Path) -> list[tuple[Path, int, int]]:
    """Return merged (shard_path, start_byte, end_byte) ranges covering all PLE shards."""
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {index_path}")

    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
    by_shard: dict[str, list[str]] = defaultdict(list)
    for tensor_name, shard_name in weight_map.items():
        if tensor_name.startswith(PLE_PREFIX) and tensor_name.endswith(".weight"):
            by_shard[shard_name].append(tensor_name)

    if not by_shard:
        return []

    ranges: list[tuple[Path, int, int]] = []
    for shard_name in sorted(by_shard):
        shard_path = model_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")

        with shard_path.open("rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) != 8:
                raise ValueError(f"Truncated safetensors header: {shard_path}")
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            header = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len

        raw_spans: list[tuple[int, int]] = []
        for tname in by_shard[shard_name]:
            meta = header.get(tname)
            if not meta or "data_offsets" not in meta:
                continue
            lo, hi = meta["data_offsets"]
            raw_spans.append((data_base + int(lo), data_base + int(hi)))

        if not raw_spans:
            continue

        raw_spans.sort()
        merged: list[list[int]] = [[raw_spans[0][0], raw_spans[0][1]]]
        for lo, hi in raw_spans[1:]:
            if lo <= merged[-1][1] + (1024 * 1024):  # coalesce gaps <= 1 MiB
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])

        for lo, hi in merged:
            ranges.append((shard_path, lo, hi))

    return ranges


def prewarm_ranges(ranges: list[tuple[Path, int, int]], quiet: bool = False) -> tuple[int, float]:
    t0 = time.monotonic()
    buf = bytearray(CHUNK_BYTES)
    mv = memoryview(buf)

    bytes_read = 0
    for shard_path, lo, hi in ranges:
        length = hi - lo
        with open(shard_path, "rb", buffering=0) as f:
            fd = f.fileno()
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, lo, length, os.POSIX_FADV_SEQUENTIAL)
                    os.posix_fadvise(fd, lo, length, os.POSIX_FADV_WILLNEED)
                except OSError:
                    pass

            f.seek(lo, os.SEEK_SET)
            rem = length
            while rem > 0:
                want = CHUNK_BYTES if rem >= CHUNK_BYTES else rem
                n = f.readinto(mv[:want])
                if not n:
                    break
                bytes_read += n
                rem -= n

    elapsed = max(time.monotonic() - t0, 1e-6)
    if not quiet:
        gib = bytes_read / (1024.0 ** 3)
        mb_s = (bytes_read / (1024.0 ** 2)) / elapsed
        print(
            f"Prewarmed PLE table: {gib:.2f} GiB across {len({p for p, _, _ in ranges})} shard(s) "
            f"in {elapsed:.2f} s ({mb_s:.0f} MiB/s)",
            flush=True,
        )
    return bytes_read, elapsed


def evict_non_ple_shards(model_dir: Path, ple_shards: set[Path]) -> int:
    """Drop non-PLE safetensors shards (already uploaded to VRAM) from Linux page cache."""
    if not hasattr(os, "posix_fadvise"):
        return 0
    evicted = 0
    for shard in sorted(model_dir.glob("*.safetensors")):
        resolved = shard.resolve()
        if resolved in ple_shards:
            continue
        try:
            fd = os.open(str(resolved), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                evicted += 1
            finally:
                os.close(fd)
        except OSError:
            pass
    return evicted


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sequentially prewarm Qwen4 PLE n-gram table into host RAM page cache."
    )
    parser.add_argument("model_dir", type=Path, help="Path to Qwen4-35B-A3B safetensors directory")
    parser.add_argument(
        "--check-ram",
        action="store_true",
        help=f"Skip cleanly if system RAM is below {MIN_AUTO_RAM_GIB:.0f} GiB",
    )
    parser.add_argument(
        "--evict-non-ple",
        action="store_true",
        help="Drop non-PLE weight shards from page cache first (safe once server has loaded weights to VRAM)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print PLE byte ranges without reading")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    if args.check_ram:
        ram = total_ram_gib()
        if ram > 0 and ram < MIN_AUTO_RAM_GIB:
            if not args.quiet:
                print(
                    f"Skipping PLE prewarm: host RAM ({ram:.1f} GiB) < {MIN_AUTO_RAM_GIB:.0f} GiB",
                    flush=True,
                )
            return 0

    def display_path(p: Path) -> str:
        try:
            rel = p.relative_to(Path.home())
            return "~" if str(rel) == "." else f"~/{rel}"
        except ValueError:
            return str(p)

    ranges = find_ple_ranges(model_dir)
    if not ranges:
        if not args.quiet:
            print(f"No PLE n-gram tensors found in {display_path(model_dir)}", flush=True)
        return 0

    total_gib = sum(hi - lo for _, lo, hi in ranges) / (1024.0 ** 3)
    if args.dry_run:
        print(f"PLE prewarm plan for {display_path(model_dir)}: {total_gib:.2f} GiB across {len(ranges)} span(s)")
        for shard_path, lo, hi in ranges:
            print(f"  {shard_path.name}: {lo}..{hi} ({(hi - lo) / (1024.0 ** 3):.2f} GiB)")
        return 0

    if args.evict_non_ple:
        ple_shards = {p.resolve() for p, _, _ in ranges}
        evict_non_ple_shards(model_dir, ple_shards)

    prewarm_ranges(ranges, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
