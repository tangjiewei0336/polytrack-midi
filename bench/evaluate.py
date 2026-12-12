"""Pitch-set and fixed-line metrics on isolated vocal mixes. No labels enter the decoder."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from polytrack.vocals import split_audio, trace_voices


def scores(ref, hyp):
    """Compare rounded semitones at common timestamps. A unison counts once in set F1."""
    assert len(ref) == len(hyp)

    def present(matrix):
        result = np.zeros((len(ref), 128), dtype=bool)
        for col in matrix.T:
            result[np.arange(len(col)), np.clip(col, 0, 127)] = True
        return result[:, 1:]

    r, h = present(ref), present(hyp)
    tp = int((r & h).sum())
    refsize = int(r.sum())
    hypsize = int(h.sum())
    match = np.array([[int(((a == b) & (a > 0)).sum()) for b in hyp.T] for a in ref.T])
    idx = linear_sum_assignment(-match)
    pure = int(match[idx].sum())
    return dict(
        precision=tp / max(1, hypsize),
        recall=tp / max(1, refsize),
        set_f1=2 * tp / max(1, refsize + hypsize),
        line_f1=2 * pure / max(1, int((ref > 0).sum() + (hyp > 0).sum())),
        count_accuracy=float((h.sum(1) == r.sum(1)).mean()),
        extra_rate=float((h.sum(1) > r.sum(1)).mean()),
        ref_polyphony=float(r.sum(1).mean()),
        predicted_polyphony=float(h.sum(1).mean()),
    )


def read_case(folder, channels):
    a = np.loadtxt(folder / "f0.csv", delimiter=",", skiprows=1, ndmin=2)
    tracks = [sf.read(folder / f"s{i}.wav", dtype="float32", always_2d=True) for i in channels]
    sr = tracks[0][1]
    assert len(set((len(x), s) for x, s in tracks)) == 1
    sources = np.stack([x.mean(1) for x, s in tracks])
    mix = sources.sum(0)
    mix = mix / max(np.max(np.abs(mix)), 0.01) * 0.85
    times = np.arange(0.01, len(mix) / sr, 0.01)
    ii = np.clip(np.searchsorted(a[:, 0], times), 1, len(a) - 1)
    ii -= times - a[ii - 1, 0] < a[ii, 0] - times
    freq = a[ii][:, channels]
    ref = np.where(freq > 0, np.rint(69 + 12 * np.log2(np.maximum(freq, 1) / 440)), 0).astype(int)
    return mix, sources, sr, ref, times


def as_frames(events, times):
    hyp = np.zeros((len(times), max(1, len(events))), int)
    for j, voice in enumerate(events):
        for p, a, b, _ in voice:
            hyp[(a <= times) & (times < b), j] = p
    return hyp


def sdr_improvement(voices, mixture, sources):
    """Permutation-invariant SI-SDR improvement. Missing outputs fall back to mixture."""

    def si(x, y):
        x = x.astype("d") - x.mean()
        y = y.astype("d") - y.mean()
        target = y * (np.sum(x * y) / (np.sum(y**2) + 1e-12))
        return 10 * np.log10((1e-10 + np.sum(target**2)) / (1e-10 + np.sum((x - target) ** 2)))

    estimates = [x.reshape(len(x), -1).mean(axis=1) for x in voices]
    estimates.extend([mixture] * max(0, len(sources) - len(estimates)))
    matrix = np.array([[si(v, ref) - si(mixture, ref) for v in estimates] for ref in sources])
    return float(np.mean(matrix[linear_sum_assignment(-matrix)]))


def evaluate(folder, channels, opts, with_audio=True):
    x, src, sr, ref, times = read_case(folder, channels)
    events = trace_voices(x, sr, **opts)
    metrics = scores(ref, as_frames(events, times))
    if with_audio and len(channels) > 1:
        metrics["si_sdri_db"] = sdr_improvement(split_audio(x, sr, events), x, src)
    metrics.update(
        song=folder.name,
        channels=channels,
        emitted=len(events),
        seconds=round(len(x) / sr, 2),
        note_counts=list(map(len, events)),
    )
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path, nargs="+")
    parser.add_argument("--subsets", default="1,12,123,1234")
    parser.add_argument("--sensitivity", type=float, default=0.5)
    parser.add_argument("--skip-audio", action="store_true")
    args = parser.parse_args()
    cases = (
        ["".join(g) for size in range(1, 5) for g in itertools.combinations("1234", size)]
        if args.subsets == "all"
        else args.subsets.split(",")
    )
    for folder, subset in itertools.product(args.case, cases):
        print(
            json.dumps(
                evaluate(
                    folder,
                    list(map(int, subset)),
                    dict(sensitivity=args.sensitivity),
                    not args.skip_audio,
                )
            ),
            flush=True,
        )
