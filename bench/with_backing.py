"""End-to-end test. Add deterministic percussive interference or use the published organ mix."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.evaluate import as_frames, read_case, scores
from polytrack.audio import RATE, separate
from polytrack.vocals import trace_voices


def overlay(x, sr):
    # Fixed signal unrelated to labels. This stresses separation, not musicianship.
    rng = np.random.default_rng(195)
    noise = np.zeros_like(x)
    for i, a in enumerate(np.arange(0, len(x) / sr, 0.25)):
        y = noise[round(a * sr) : round((a + 0.24) * sr)]
        t = np.arange(len(y)) / sr
        y += 0.09 * np.diff(rng.normal(size=len(t)), prepend=0.0) * np.exp(-45 * t)
        if i % 4 == 0:
            y += np.sin(2 * np.pi * (52 * t + 2.2 * (1 - np.exp(-t * 50)))) * np.exp(-13 * t)
        if i % 4 == 2:
            y += 0.52 * rng.normal(size=len(t)) * np.exp(-20 * t)
    return x + noise * (x.std() / noise.std())


def evaluate(folder, mode, device):
    x, _, sr, ref, times = read_case(folder, [1, 2, 3, 4])
    if mode == "organ":
        x, sr = sf.read(folder / "organ_mix.wav", dtype="float32")
    else:
        x = overlay(x, sr)
    assert sr == RATE
    if x.ndim == 1:
        x = np.column_stack((x, x))
    v = separate(x, device)["vocals"]
    events = trace_voices(v, sr)
    m = scores(ref, as_frames(events, times))
    return dict(
        song=folder.name,
        backing=mode,
        emitted=len(events),
        **{k: round(n, 4) for k, n in m.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", type=Path, nargs="+")
    p.add_argument("--backing", choices=["percussion", "organ"], default="percussion")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    for folder in args.case:
        print(json.dumps(evaluate(folder, args.backing, args.device)), flush=True)
