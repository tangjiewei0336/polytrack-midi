"""Deterministic pitched vowel-like signals. Synthetic controls only, not a vocal corpus."""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def synth(patterns, sr=22050, tempo=125):
    period = 60 / tempo
    times = np.arange(round(sr * len(patterns[0]) * period)) / sr
    audio = []
    labels = []
    for i, pitches in enumerate(patterns):
        y = times * 0
        f = times * 0
        for k, note in enumerate(pitches):
            if not note:
                continue
            seg = times - period * k
            start = 0.012 + i * 0.01
            active = (seg >= start) & (seg < period - 0.04)
            u = seg[active] - start
            freq = (
                440
                * 2 ** ((note - 69) / 12)
                * (1 + 0.006 * np.sin(2 * np.pi * (4.8 + i * 0.37) * u + i))
            )
            phase = 2 * np.pi * np.cumsum(freq) / sr
            # Independent timbres, attacks, phase and vibrato.
            wave = sum(
                np.sin(phase * h + 0.34 * h * i)
                * (1 + 0.27 * np.sin(h + i))
                / (h ** (1.05 + 0.08 * i))
                for h in range(1, 11)
            )
            y[active] = wave * np.clip(np.minimum(u, period - 0.04 - start - u) / 0.025, 0, 1)
            f[active] = freq
        audio.append(y * 0.18 * (1 - 0.085 * i))
        labels.append(f)
    return times, np.array(audio), np.array(labels)


def fixtures(root):
    part = [
        (69, 71, 72, 74, 76, 74, 72, 71),
        (64, 67, 67, 69, 67, 65, 64, 62),
        (60, 62, 64, 65, 60, 62, 60, 59),
        (45, 43, 48, 50, 48, 46, 45, 43),
    ]
    for slug, rows in [
        ("triads", part),
        ("octaves", [part[0], tuple(v - 12 for v in part[0])]),
        ("rests", [part[0], (0, 0, 67, 69, 0, 65, 64, 62), (0, 0, 0, 65, 0, 62, 60, 59)]),
        (
            "crossing",
            [(60, 62, 64, 65, 67, 69, 71, 72), tuple(reversed((60, 62, 64, 65, 67, 69, 71, 72)))],
        ),
    ]:
        d = root / slug
        d.mkdir(parents=True, exist_ok=True)
        t, y, f = synth(rows)
        for j, x in enumerate(y):
            sf.write(d / f"s{j + 1}.wav", x, 22050, subtype="FLOAT")
        np.savetxt(
            d / "f0.csv",
            np.column_stack((t, f.T))[::110],
            delimiter=",",
            header="time," + ",".join(f"s{i + 1}" for i in range(len(f))),
            comments="",
        )


if __name__ == "__main__":
    fixtures(Path(sys.argv[1]))
