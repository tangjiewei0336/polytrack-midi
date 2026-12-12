"""Test audibility of a second, softer part with fixed thresholds on held-out excerpts."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.evaluate import as_frames, read_case, scores
from polytrack.vocals import trace_voices


def evaluate(folder, channels, db, sensitivity):
    _, src, sr, ref, times = read_case(folder, channels)
    lead, backing = src / np.maximum(np.std(src, axis=1, keepdims=True), 1e-8)
    mix = lead + backing * (10 ** (db / 20))
    tracks = trace_voices(0.85 * mix / np.max(np.abs(mix)), sr, sensitivity=sensitivity)
    hyp = as_frames(tracks, times)
    overlap = (ref > 0).all(axis=1) & (ref[:, 0] != ref[:, 1])
    hits = np.any(hyp == ref[:, 1:], axis=1) & overlap
    both = np.any(hyp == ref[:, :1], axis=1) & hits
    return dict(
        song=folder.name,
        channels=channels,
        relative_db=db,
        sensitivity=sensitivity,
        emitted=len(tracks),
        overlap=int(overlap.sum()),
        harmony_hits=int(hits.sum()),
        both_hits=int(both.sum()),
        line_f1=round(scores(ref, hyp)["line_f1"], 4),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, nargs="+")
    parser.add_argument("--sensitivity", type=float, default=0.5)
    args = parser.parse_args()
    for folder in args.case:
        for channels in ([1, 2], [3, 4]):
            for db in (0, -6, -12, -18):
                print(json.dumps(evaluate(folder, channels, db, args.sensitivity)), flush=True)
