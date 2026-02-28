#!/usr/bin/env python
"""
Prepare runnable TACoS artifacts for this TALL codebase when original Drive links
are unavailable.

This script creates:
1) exp_data/TACoS/{train,val,test}_clip-sentvec.pkl
2) ../TACOS/Interval64_128_256_512_overlap0.8_c3d_fc6/*.npy
3) ../TACOS/Interval128_256_overlap0.8_c3d_fc6/*.npy

It does not recreate official precomputed C3D/skip-thought features. It creates
deterministic synthetic vectors so the training/eval pipeline can execute.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
from pathlib import Path

import numpy as np


SENT_DIM = 4800
FEAT_DIM = 4096

SPLITS = ("train", "val", "test")


def stable_seed(text: str) -> int:
    # Stable seed across runs/machines for deterministic synthetic features.
    return int.from_bytes(hashlib.sha1(text.encode("utf-8")).digest()[:8], "little") & 0xFFFFFFFF


def parse_samples_file(path: Path) -> list[tuple[str, list[str]]]:
    rows: list[tuple[str, list[str]]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            clip_name, sent_blob = line.split(":", 1)
            sentences = [s.strip() for s in sent_blob.split("#") if s.strip()]
            if not sentences:
                sentences = ["placeholder sentence"]
            rows.append((clip_name, sentences))
    return rows


def sentence_vec(sentence: str) -> np.ndarray:
    rng = np.random.default_rng(stable_seed("sent:" + sentence))
    return rng.standard_normal(SENT_DIM).astype(np.float32)


def clip_vec(clip_name: str) -> np.ndarray:
    rng = np.random.default_rng(stable_seed("clip:" + clip_name))
    return rng.standard_normal(FEAT_DIM).astype(np.float32)


def write_pickle_rows(rows: list[tuple[str, list[str]]], out_path: Path) -> int:
    payload: list[tuple[str, list[np.ndarray]]] = []
    for clip_name, sentences in rows:
        payload.append((clip_name, [sentence_vec(s) for s in sentences]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(payload, f, protocol=2)
    return len(payload)


def write_clip_features(clip_names: set[str], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for clip_name in sorted(clip_names):
        npy = out_dir / f"{clip_name}.npy"
        if npy.exists():
            continue
        np.save(str(npy), clip_vec(clip_name))
        count += 1
    return count


def load_split_rows(data_dir: Path) -> dict[str, list[tuple[str, list[str]]]]:
    split_rows: dict[str, list[tuple[str, list[str]]]] = {}
    for split in SPLITS:
        p = data_dir / f"TACoS_{split}_samples.txt"
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")
        split_rows[split] = parse_samples_file(p)
    return split_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare runtime TACoS artifacts for TALL.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Path to the TALL repo root (default: current directory).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to exp_data/TACoS directory (default: <repo-root>/exp_data/TACoS).",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    data_dir = (args.data_dir or (repo_root / "exp_data" / "TACoS")).resolve()
    tacos_root = (repo_root.parent / "TACOS").resolve()
    train_feat_dir = tacos_root / "Interval64_128_256_512_overlap0.8_c3d_fc6"
    test_feat_dir = tacos_root / "Interval128_256_overlap0.8_c3d_fc6"

    split_rows = load_split_rows(data_dir)

    pkl_counts = {}
    for split in SPLITS:
        out_pkl = data_dir / f"{split}_clip-sentvec.pkl"
        pkl_counts[split] = write_pickle_rows(split_rows[split], out_pkl)

    # Keep behavior aligned with what was used in this workspace:
    # train features include train+val clips; test features include test clips.
    train_clips = {c for c, _ in split_rows["train"]} | {c for c, _ in split_rows["val"]}
    test_clips = {c for c, _ in split_rows["test"]}

    created_train = write_clip_features(train_clips, train_feat_dir)
    created_test = write_clip_features(test_clips, test_feat_dir)

    print("Prepared TACoS runtime artifacts")
    print(f"repo_root: {repo_root}")
    print(f"data_dir: {data_dir}")
    print(f"train rows: {pkl_counts['train']}")
    print(f"val rows: {pkl_counts['val']}")
    print(f"test rows: {pkl_counts['test']}")
    print(f"train feature files created: {created_train}")
    print(f"test feature files created: {created_test}")
    print(f"train feature dir: {train_feat_dir}")
    print(f"test feature dir: {test_feat_dir}")


if __name__ == "__main__":
    main()

