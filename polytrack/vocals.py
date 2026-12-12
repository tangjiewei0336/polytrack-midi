"""Multipitch decoding and conservative harmonic masks for a mixed vocal stem.

Tracks describe simultaneous musical lines. No singer identity is inferred.
"""

import numpy as np
import soxr
from scipy import ndimage, signal

from .lines import order_lines
from .pitch import basic

NOTES = np.arange(36, 90)
F0 = 440 * 2.0 ** ((NOTES - 69) / 12)
DT = 256 / 22050
HARM = np.arange(1, 9)


def _features(x, sr):
    """Measure partials including small tuning deviations. Do not sum anti-phase channels."""
    if x.ndim == 1:
        x = x[:, None]
    y = soxr.resample(x, sr, 22050)
    mono = y.mean(axis=1)
    if np.std(mono) < 0.35 * np.std(y):
        mono = y[:, np.argmax(y.std(axis=0))]
    t, frames, onsets = basic(mono, 22050)
    frames = frames[:, NOTES - 21]
    onsets = onsets[:, NOTES - 21]
    win, nfft = 2048, 4096
    padded = np.pad(y, ((win // 2, win // 2), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, win, axis=0)[::256][: len(t)]
    kernel = np.hanning(win).astype("f")
    bins = F0[:, None, None] * HARM[:, None] * 2 ** (np.arange(-2, 3) / 60)
    ix = np.minimum(np.rint(bins * nfft / 22050).astype(int), nfft // 2)
    partials = np.zeros((len(t), len(NOTES), len(HARM)), dtype="f")
    level = np.zeros(len(t), dtype="f")
    for a in range(0, len(t), 256):
        w = windows[a : a + 256]
        amp = np.abs(np.fft.rfft(w * kernel, nfft, axis=-1)).mean(axis=1)
        peak = amp[:, 12:1000].max(axis=1)
        level[a : a + len(w)] = peak
        # Contrast against nearby bins reduces broadband and speech-like responses.
        floor = ndimage.uniform_filter1d(amp, 33, axis=1)
        z = np.maximum(amp - 0.62 * floor, 0) / np.maximum(peak[:, None], 1e-8)
        partials[a : a + len(w)] = z[:, ix].max(axis=3) ** 0.57
    loud = np.clip((level / max(np.percentile(level, 98), 0.01) - 0.014) * 12, 0, 1)
    return t, frames, onsets, partials, loud


def _path(scores, threshold):
    # A rest is a real state; switching to a new pitch incurs a distance penalty.
    n = len(NOTES)
    delta = abs(NOTES[:, None] - NOTES)
    trans = np.zeros((n + 1, n + 1), dtype="f")
    trans[:n, :n] = np.where(delta == 0, 0.0, 0.54 + 0.065 * np.minimum(delta, 14))
    trans[-1, :n] = 0.70
    trans[:n, -1] = 0.35
    values = np.zeros(n + 1, dtype="f")
    back = np.zeros((len(scores), n + 1), dtype="int16")
    order = np.arange(n + 1)
    for i, row in enumerate(scores):
        cost = values[:, None] - trans
        back[i] = np.argmax(cost, axis=0)
        values = cost[back[i], order]
        values[:-1] += row - threshold
    seq = np.zeros(len(scores), dtype=int)
    state = np.argmax(values)
    for i in reversed(range(len(scores))):
        seq[i] = state if state < n else -1
        state = back[i, state]
    return seq


def _events(seq, onsets, prob, duration, min_frames):
    edges = np.r_[0, np.where(np.diff(seq) != 0)[0] + 1, len(seq)]
    events = []
    for a, b in zip(edges, edges[1:]):
        j = seq[a]
        if j < 0 or b - a < min_frames:
            continue
        attacks = signal.find_peaks(onsets[a:b, j], distance=9, height=0.48, prominence=0.23)[0] + a
        cuts = [a] + [p for p in attacks if min(p - a, b - p) >= min_frames] + [b]
        for lo, hi in zip(cuts, cuts[1:]):
            strength = float(np.median(prob[lo:hi, j]))
            vel = int(np.clip(50 + strength * 53, 48, 110))
            events.append((int(NOTES[j]), float(lo * DT), float(min(hi * DT, duration)), vel))
    return events


def trace_voices(x, sr, max_voices=4, sensitivity=0.5):
    """Return 0..max_voices monophonic lists of (pitch,start,end,velocity)."""
    if not 1 <= max_voices <= 6 or not 0 <= sensitivity <= 1:
        raise ValueError("voices must be 1..6 and sensitivity 0..1")
    if not len(x) or np.max(np.abs(x)) < 1.0e-5:
        return []
    t, p, o, partial, loud = _features(np.asarray(x, dtype="f"), sr)
    # Attribute each pitch only the partials not already explained by a stronger line.
    weights = np.array([0.34, 0.20, 0.15, 0.11, 0.07, 0.055, 0.04, 0.035], dtype="f")
    energy = partial @ weights
    fund = partial[:, :, 0]
    spectral = np.clip((0.7 * energy + 0.3 * fund) * 1.48, 0, 1)
    prior = ndimage.gaussian_filter1d(p, 0.95, axis=0)
    base = (0.49 * prior + 0.51 * spectral) * loud[:, None]
    # When a high and a low octave are both present, prefer the upper melodic line.
    high = np.zeros_like(base)
    high[:, 12:] = np.clip((prior[:, :-12] - 0.29) * 3.4, 0, 1)
    base += high * np.clip((prior - 0.28) * 1.6, 0, 1) * 0.16
    ratio = F0[None, :, None] * HARM / F0[:, None, None]
    nearest = np.maximum(np.round(ratio), 1)
    collision = np.abs(np.log2(ratio / nearest)) * 12 < 0.51
    unclaimed = np.ones_like(partial)
    allowed = np.ones_like(base)
    paths = []
    for voice in range(max_voices):
        if voice == 0:
            score = base
            thresh = 0.305
        else:
            residual = (partial * unclaimed) @ weights
            novel = np.clip(residual / (0.015 + energy), 0, 1)
            score = (base * (0.47 + 0.53 * novel)) * allowed
            # Dense chords mask their quieter inner voices. Only lower the
            # threshold for a recurring second line with substantial support.
            dense = voice >= 2 and sum(b - a for _, a, b, _ in paths[1]) > 0.19 * len(x) / sr
            thresh = (0.268 if dense else 0.316) + (0.5 - sensitivity) * 0.19
        smooth = ndimage.gaussian_filter1d(score, 1.35, axis=0)
        seq = _path(smooth, thresh)
        ev = _events(seq, o, base, len(x) / sr, 5 if not voice else 8)
        if not ev:
            break
        paths.append(ev)
        # Suppress near-duplicates during glides; retain octave candidates only with
        # independent neural evidence. An octave cannot be resolved by partials alone.
        idx = np.where(seq >= 0)[0]
        prev = seq[idx]
        delta = np.abs(NOTES[None, :] - NOTES[prev, None])
        allowed[idx] *= delta >= 2
        # At low F0 two adjacent semitone bins can be the same broadened peak.
        small = np.abs(F0[None, :] - F0[prev, None]) < 21
        allowed[idx] *= np.where(small, np.clip((prior[idx] - 0.16) * 2.8, 0.0, 1.0), 1.0)
        distance = NOTES[None, :] - NOTES[prev, None]
        harmonic = (nearest[prev, :, 0] > 1) & (
            np.abs(12 * np.log2(ratio[prev, :, 0] / nearest[prev, :, 0])) < 1.45
        )
        allowed[idx] *= np.where(harmonic & (distance != 12), 0.22, 1.0)
        allowed[idx] *= np.where(distance == 12, np.clip(0.57 + prior[idx], 0, 1), 1.0)
        allowed[idx] *= np.where(distance < -10, np.clip(0.37 + 2.6 * fund[idx], 0.35, 1.0), 1.0)
        overlap = collision[prev]
        keep = (~overlap).astype("f")
        octave = (NOTES[None, :] - NOTES[prev, None]) == 12
        keep = np.where(
            octave[:, :, None], np.clip((prior[idx] - 0.26) * 3.0, 0, 0.94)[:, :, None], keep
        )
        unclaimed[idx] *= keep
        # Don't let the next decoder inherit short fragments at a voice's boundaries.
        allowed[seq < 0] = 0
    if len(paths) > 1:
        paths = order_lines(paths, len(t), DT)
    return [[(p, a, min(b, len(x) / sr), vel) for p, a, b, vel in path] for path in paths]


def split_audio(x, sr, voices):
    """Reconstruct pitch-guided estimates in chunks; their sum follows the input stem."""
    if not voices:
        return []
    x = np.asarray(x, dtype="f")
    if len(voices) == 1:
        return [x.copy()]
    if x.ndim == 1:
        x = x[:, None]
    win = max(256, 2 ** round(np.log2(0.086 * sr)))
    hop = win // 4
    # Each interior chunk is hop-aligned with a full window of context on both sides.
    buffers = [np.zeros_like(x) for v in voices]
    stride = hop * 160
    for start in range(0, len(x), stride):
        lo = max(0, start - win)
        stop = min(start + stride, len(x))
        hi = min(stop + win, len(x))
        y = x[lo:hi]
        if len(y) < win:
            y = np.pad(y, ((0, win - len(y)), (0, 0)))
        freq, times, z = signal.stft(y.T, sr, nperseg=win, noverlap=win - hop)
        timeline = times + lo / sr
        masks = np.zeros((len(voices), len(times), len(freq)), dtype="f")
        for j, seq in enumerate(voices):
            for pitch, a, b, _ in seq:
                if a > timeline[-1] + 0.04 or b < timeline[0] - 0.04:
                    continue
                use = (timeline >= a - 0.025) & (timeline <= b + 0.025)
                f0 = 440 * 2 ** ((pitch - 69) / 12)
                pos = np.maximum(1, np.rint(freq / f0))
                bandwidth = np.clip(15 + freq * 0.018, 16, f0 * 0.31)
                closeness = np.exp(-0.5 * ((freq - f0 * pos) / bandwidth) ** 2)
                template = 0.004 + closeness / np.sqrt(pos)
                masks[j, use] = np.maximum(masks[j, use], template)
        masks = ndimage.gaussian_filter1d(masks, 0.9, axis=1)
        masks[0] += 1.0e-6
        masks /= masks.sum(axis=0, keepdims=True)
        for buf, mask in zip(buffers, masks):
            _, w = signal.istft(z * mask.T, sr, nperseg=win, noverlap=win - hop)
            buf[start:stop] = w.T[start - lo : stop - lo]
    return buffers
