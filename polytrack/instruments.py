"""Beat estimation and note extraction on the original source clock.

All event times are seconds. The grid only adjusts small onset errors;
it does not force e.g. swing, fills or a live performance onto a grid.
"""

from __future__ import annotations

import numpy as np
import soxr
from scipy import fft, ndimage, signal

from .pitch import basic

Note = tuple[int, float, float, int]
_FPS = 200


def _mono(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x
    mid = x.mean(axis=1)
    if np.std(mid) < 0.3 * np.std(x[:, 0]):
        return x[:, 0]  # near-cancelling channels
    return mid


def _spectra(x, width, hop, size):
    """Bound peak memory even on long stereo tracks."""
    padded = np.pad(x, width // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[:-1:hop]
    window = np.hanning(width).astype(np.float32)
    for i in range(0, len(frames), 1024):
        yield np.abs(fft.rfft(frames[i : i + 1024] * window, n=size))


def _bands(x, sr):
    """Band-limited energy and onsets, with overlapping kick and snare tails."""
    x = soxr.resample(x, sr, 20000)
    # 40 ms analysis window, 5 ms hop, 25 Hz bins.
    ranges = [(1, 6), (6, 16), (16, 56), (56, 160), (160, 240), (240, 400)]
    frames = []
    prev = np.zeros((1, 401), dtype=np.float32)
    for mag in _spectra(x, 800, 100, 800):
        z = np.sqrt(mag)
        diff = np.maximum(0, np.diff(z, prepend=prev, axis=0))
        prev = z[-1:]
        frames.append(
            [(np.linalg.norm(mag[:, a:b], axis=1), diff[:, a:b].mean(1)) for a, b in ranges]
        )
    return np.concatenate(frames, axis=2).transpose(1, 0, 2)


def estimate_tempo(x, sr) -> tuple[float, float]:
    """Estimate one BPM and beat phase in [0, 60/BPM), not a bar downbeat.

    Falls back to (120, 0) if there is insufficient rhythmic evidence.
    Like other pulse trackers this can return half or double time.
    """
    if len(x) < 1.5 * sr:
        return 120.0, 0.0
    _, flux = _bands(_mono(x), sr)
    # Bandwise pulse spectra keep opposing accents from cancelling out.
    scale = np.percentile(flux, 99, axis=1)
    flux = flux / np.maximum(scale[:, None], max(1e-6, scale.max() * 0.10))
    flux = ndimage.gaussian_filter1d(flux, 1.1, axis=1)
    flux = np.maximum(0, flux - ndimage.uniform_filter1d(flux, 37, axis=1))
    if np.count_nonzero(flux.max(axis=0) > 0.1) < 8:
        return 120.0, 0.0
    n = fft.next_fast_len(max(65536, 5 * flux.shape[1]))
    strength = np.linalg.norm(fft.rfft(flux, n=n, axis=1), axis=0)
    resolution = 60 * _FPS / n
    k = np.arange(round(57 / resolution), round(205 / resolution))
    # Subdivision support, with less weight on higher harmonics of tempo.
    score = strength[k] + 0.74 * strength[2 * k] + 0.33 * strength[3 * k] + 0.3 * strength[4 * k]
    score *= np.exp(-0.32 * np.log2(k * resolution / 117) ** 2)
    i = np.argmax(score)
    bpm = float(k[i] * resolution)
    if 0 < i < len(score) - 1:
        a, b, c = map(float, score[i - 1 : i + 2])
        bpm += 0.5 * (a - c) / min(-1e-9, a - 2 * b + c) * resolution
    if abs(bpm - round(bpm)) < min(0.08, 1.5 / (len(x) / sr)):
        bpm = round(bpm)
    bpm = round(float(bpm), 3)
    period = 60 / bpm
    # Weight the kick body more than competing offbeat hats.
    combined = flux.sum(axis=0) + 3 * flux[0] + flux[1]
    phases = ((np.arange(len(combined)) + 1) / (_FPS * period)) % 1.0
    folded = np.bincount((phases * 512).astype(int), weights=combined, minlength=512)
    peak = np.argmax(ndimage.gaussian_filter1d(folded, 0.016 * 512 / period, mode="wrap"))
    return bpm, float(period * (peak + 0.5) / 512)


def _snap(t, bpm, beat0):
    step = 15 / bpm
    tick = beat0 + round((t - beat0) / step) * step
    return max(0.0, tick if abs(t - tick) < min(0.024, 0.22 * step) else t)


def _drums(x, sr):
    """Detect short attacks per band. Multiple lanes can trigger at once."""
    power, flux = _bands(x, sr)
    raw = ndimage.gaussian_filter1d(power, 1, axis=1)
    level = np.maximum(np.percentile(power, 99, axis=1), 0.2 * power.max(axis=1))
    level = np.maximum(level, max(1e-6, level.max() * 0.005))
    env = raw / level[:, None]
    attack = ndimage.gaussian_filter1d(flux, 1, axis=1)
    attack /= np.maximum(np.percentile(attack, 99.5, axis=1, keepdims=True), 1e-6)
    rise = np.maximum(env - np.pad(env, ((0, 0), (6, 0)))[:, :-6], 0)
    kick = rise[0]
    noise = 0.4 * rise[2] + 0.6 * rise[3]
    snare = 0.55 * rise[1] + 0.45 * noise
    hats = 0.78 * rise[5] + 0.22 * rise[4]
    result = {}
    for name, curve, band, threshold in [
        ("kick", kick, 0, 0.26),
        ("snare", snare, 1, 0.19),
        ("hats", hats, 5, 0.15),
    ]:
        peaks, _ = signal.find_peaks(
            np.pad(curve, 1), height=threshold, distance=10, prominence=threshold / 2
        )
        for i in peaks - 1:
            sl = slice(max(0, i - 5), i + 5)
            lo, mid, top = (c[sl].max() for c in (kick, noise, hats))
            body = rise[1, sl].max()
            low_power = raw[0, sl].max()
            high_power = raw[2:5, sl].max()
            if name == "kick":
                if (body > 2 * lo and lo < 0.36) or low_power < 0.16 * high_power:
                    continue
                p, length = 36, 0.105
            elif name == "snare":
                # Kick attacks can excite both the snare body and noise bands.
                # Require independent mid-band energy, including on layered hits.
                if mid < 0.12 or body < 0.24 or high_power < 0.065 * low_power:
                    continue
                if lo > 0.34 and (body < 0.60 or body < 0.85 * lo):
                    continue
                p, length = 38, 0.085
            else:
                if (
                    top < 0.70 * mid
                    or attack[5, sl].max() < 0.25
                    or raw[5, sl].max() < 0.012 * low_power
                    or (body > 0.5 and top < 1.1 * mid)
                ):
                    continue
                tail = env[5, i + 11 : i + 28]
                sustain = float(tail.mean()) if len(tail) else 0.0
                if sustain > 0.50 and lo > 0.4 and top > 0.35:
                    p, length = 49, 0.31
                elif sustain > 0.36:
                    p, length = 46, 0.13
                else:
                    p, length = 42, 0.051
            t = (i - 1) / _FPS
            velocity = int(np.clip(35 + (52 if band == 5 else 69) * np.sqrt(curve[i]), 27, 124))
            result.setdefault("cymbals" if p == 49 else name, []).append(
                (p, max(0.0, t), t + length, velocity)
            )
    return result


def _bass(x, sr):
    """Track local fundamental peaks, suppress short glitches, split re-attacks."""
    # 160 ms gives useful resolution even for a low E string.
    x = soxr.resample(x, sr, 3200)
    spectra = np.concatenate([z[:, :268].copy() for z in _spectra(x, 512, 32, 2048)])
    f = np.arange(16, 134)
    rows = np.arange(len(spectra))
    core = spectra[:, f]
    peaks = core == ndimage.maximum_filter1d(core, 7, axis=1)
    # Let strong upper partials reinforce an existing candidate fundamental.
    score = core + 0.55 * np.minimum(2 * core, spectra[:, 2 * f])
    k = f[(peaks * score).argmax(axis=1)]
    a, b, c = np.log(spectra[rows[:, None], k[:, None] + [-1, 0, 1]] + 1e-8).T
    hz = (k + np.clip(0.5 * (a - c) / np.minimum(-1e-6, a - 2 * b + c), -0.5, 0.5)) * 3200 / 2048
    midi = 69 + 12 * np.log2(np.maximum(10, hz) / 440)
    strength = spectra[rows, k]
    ref = max(1e-5, float(np.percentile(strength, 98)), float(strength.max()) * 0.15)
    midi[strength < 0.11 * ref] = 0
    pitches = np.rint(ndimage.median_filter(midi, 11)).astype(int)
    # Suppress short, unstable fragments from pitch bends and decaying notes.
    # Fill a short dip only when it bridges the same pitch.
    cuts = np.flatnonzero(np.diff(pitches, prepend=-1, append=-1))
    for i, j in zip(cuts, cuts[1:]):
        if i and j < len(pitches) and j - i <= 7 and pitches[i - 1] == pitches[j]:
            pitches[i:j] = pitches[j]
    # Vibrato and downward pitch bends at release can briefly cross a semitone.
    for i, j in zip(cuts, cuts[1:]):
        if j - i <= 9 and i > 0 and abs(pitches[i] - pitches[i - 1]) == 1:
            pitches[i:j] = pitches[i - 1]
    cuts = np.flatnonzero(np.diff(pitches, prepend=-1, append=-1))
    notes = []
    for i, j in zip(cuts, cuts[1:]):
        if not pitches[i] or j - i < 7 or strength[i:j].max() < 0.18 * ref:
            continue
        dips, _ = signal.find_peaks(-strength[i:j], prominence=0.14 * ref, distance=9)
        bounds = [i] + [i + d for d in dips if 6 <= d <= j - i - 6] + [j]
        for left, right in zip(bounds, bounds[1:]):
            velocity = int(np.clip(36 + 60 * np.sqrt(strength[left:right].max() / ref), 35, 115))
            # Correct the symmetric FFT window reaching into silence before
            # short, well-separated notes. Preserve legato pitch boundaries.
            attack = left + (3 if left and not pitches[left - 1] else 0)
            end = right - (2 if right < len(pitches) and not pitches[right] else 0)
            if end - attack < 5:
                attack, end = left, right
            notes.append((int(pitches[i]), attack / 100, end / 100, velocity))
    return notes


def _poly(x, sr):
    """Decode note spans from Basic Pitch activity, including repeated strikes."""
    times, frames, onsets = basic(x, sr)
    notes = []
    for p, (activity, onset) in enumerate(zip(frames.T, onsets.T), 21):
        if activity.max() < 0.34:
            continue
        active = ndimage.maximum_filter1d(activity, 3) > 0.25
        boundaries = np.flatnonzero(np.diff(active.astype(int), prepend=0, append=0))
        strikes = signal.find_peaks(onset, height=0.42, prominence=0.16, distance=6)[0]
        for a, b in boundaries.reshape(-1, 2):
            if b - a < 5:
                continue
            repeats = strikes[(strikes >= a + 6) & (strikes <= b - 4)]
            cuts = [a, *repeats, b]
            for i, j in zip(cuts, cuts[1:]):
                confidence = float(activity[i:j].max())
                accent = float(onset[max(0, i - 3) : i + 5].max())
                if confidence < 0.34 or (confidence < 0.49 and accent < 0.36):
                    continue
                start = int(i)
                if i == a and accent > 0.36:
                    start = max(0, i - 3) + int(onset[max(0, i - 3) : i + 5].argmax())
                stop = times[j] if j < len(times) else len(x) / sr
                if stop - times[start] < 0.045:
                    continue
                vel = round(22 + 45 * confidence + 40 * accent)
                notes.append((p, times[start], stop, vel))
    return notes


def _tidy(notes, bpm, beat0, duration, mono=False):
    """Resolve overlaps caused by snapping within a single MIDI part."""
    events = []
    next_on = {}
    for pitch, start, end, vel in sorted(notes, key=lambda n: n[1], reverse=True):
        onset = float(_snap(start, bpm, beat0))
        key = 0 if mono else pitch
        stop = float(min(duration, end, next_on.get(key, duration)))
        if stop - onset >= 0.025:
            events.append((pitch, onset, stop, vel))
            next_on[key] = onset
    return events[::-1]


def transcribe_parts(stems, sr, bpm, beat0) -> dict[str, list[Note]]:
    """Map named sample-major stems to nonempty MIDI parts in source seconds."""
    if not np.isfinite(bpm) or bpm <= 0 or not np.isfinite(beat0):
        raise ValueError("Expected positive BPM and a finite beat phase")
    results = {}
    for name in ("drums", "bass", "piano", "guitar", "other"):
        if name not in stems or len(stems[name]) == 0:
            continue
        x = _mono(stems[name])
        if np.max(np.abs(x)) < 1e-5:
            continue
        if name == "drums":
            parts = _drums(x, sr)
        elif name == "bass":
            parts = {name: _bass(x, sr)}
        elif name == "piano":
            split = {"piano_low": [], "piano_high": []}
            for note in _poly(x, sr):
                split["piano_low" if note[0] < 60 else "piano_high"].append(note)
            parts = split
        else:
            parts = {name: _poly(x, sr)}
        for key, raw in parts.items():
            clean = _tidy(raw, bpm, beat0, len(x) / sr, key == "bass")
            if clean:
                results[key] = clean
    return results
