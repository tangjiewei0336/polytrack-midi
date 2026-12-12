"""Export an offline, single-file listening desk. All times are source seconds."""

import base64
import io
import json
import math
import subprocess
import tempfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


def _recording(path, sr, length):
    """Keep playback mono, and avoid nulling an anti-phase stereo stem."""
    with sf.SoundFile(path) as f:
        audio = f.read(round(length * f.samplerate / sr), dtype="float32", always_2d=True)
        source_sr = f.samplerate
    mono = audio.mean(axis=1)
    if len(mono) == 0:
        return np.zeros(length, dtype="float32")
    if audio.shape[1] > 1 and mono.std() < 0.18 * audio.std():
        mono = audio[:, 0]
    if source_sr != sr:
        mono = soxr.resample(mono, source_sr, sr)
    return np.pad(mono[:length], (0, max(0, length - len(mono))))


def _synthesize(track, sr, length):
    """Small deterministic synthesizer for installations without a SoundFont."""
    rng = np.random.default_rng(3129)
    out = np.zeros(length, dtype="float32")
    prog = track["program"]
    for p, start, end, v in track["notes"]:
        drum = track["ch"] == 9
        off = round(start * sr)
        n = min(length - off, round(sr * (end - start + (0.65 if drum else 0.16))))
        t = np.arange(n, dtype="float32") / sr
        if drum:
            noise = rng.standard_normal(n, dtype="float32")
            if p in (35, 36):
                phase = 2 * np.pi * (54 * t + 2.9 * (1 - np.exp(-t * 51)))
                signal = np.sin(phase) * np.exp(-t * 12) + 0.14 * noise * np.exp(-t * 130)
            elif p in (37, 38, 39, 40):
                signal = np.exp(-t * 17) * (0.5 * noise + np.sin(2 * np.pi * 183 * t))
            else:
                decay = 41 if p in (42, 44) else 12 if p == 46 else 6
                signal = np.diff(noise, prepend=0.0) * 0.19 * np.exp(-t * decay)
        else:
            freq = 440 * 2 ** ((p - 69) / 12)
            phase = 2 * np.pi * freq * t
            is_bass = 32 <= prog <= 39
            sustained = 40 <= prog <= 95
            attack = 0.018 if sustained else 0.005
            decay = 0.38 if sustained else 2.3 if is_bass else 3.7
            signal = np.sin(phase)
            weights = (0.37, 0.21, 0.13) if not sustained else (0.24, 0.105, 0.048)
            for harmonic, strength in enumerate(weights, 2):
                if freq * harmonic < sr * 0.48:
                    signal += strength * np.sin(phase * harmonic) * np.exp(-t * harmonic * 0.8)
            signal *= np.minimum(1.0, t / attack) * (0.24 + 0.76 * np.exp(-t * decay))
            signal *= np.exp(-np.maximum(0.0, t - (end - start)) * 40.0)
        out[off : off + n] += signal * (v / 127) ** 1.4
    return out


def _render(track, sr, length):
    """Render one GM strip at a time, batching note-on/off events by sample."""
    spec = find_spec("pretty_midi")
    if not spec or not spec.origin:
        return _synthesize(track, sr, length)
    font = Path(spec.origin).with_name("TimGM6mb.sf2")
    if not font.is_file():
        return _synthesize(track, sr, length)
    try:
        import tinysoundfont
    except (ImportError, OSError):
        return _synthesize(track, sr, length)
    synth = tinysoundfont.Synth(samplerate=sr, gain=-6)
    bank = synth.sfload(str(font))
    ch = track["ch"]
    drum = ch == 9
    synth.program_select(
        ch, bank, 128 if drum else 0, 0 if drum else track["program"], is_drums=drum
    )
    events = []
    for pitch, start, end, velocity in track["notes"]:
        events.append((round(start * sr), velocity, pitch))
        events.append((round(end * sr), 0, pitch))
    out = np.zeros(length, dtype="float32")
    pos = 0
    for sample, vel, pitch in sorted(events) + [(length, 0, -1)]:
        while pos < sample:
            n = min(sample - pos, sr)
            stereo = np.frombuffer(synth.generate(n), dtype="float32").reshape(-1, 2)
            out[pos : pos + n] = stereo.mean(axis=1)
            pos += n
        if vel:
            synth.noteon(ch, pitch, vel)
        elif pitch >= 0:
            synth.noteoff(ch, pitch)
    return out


def _level(x, sr):
    # Use a short-block statistic to preserve sparse parts without boosting silence.
    width = sr // 8
    block = np.pad(x, (0, -len(x) % width)).reshape(-1, width)
    rms = np.sqrt(np.mean(block * block, axis=1))
    return float(max(np.quantile(rms, 0.94), rms.max() * 0.42, 1e-6))


def _mp3(x, sr):
    """Produce a seekable MP3 so a browser can account for encoder delay."""
    data = io.BytesIO()
    try:
        sf.write(data, x, sr, format="MP3", compression_level=0.70)
        return data.getvalue()
    except (TypeError, ValueError, RuntimeError):
        # Older libsndfile packages do not include an MP3 encoder.
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "part.mp3"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-f",
                    "f32le",
                    "-ar",
                    str(sr),
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "64k",
                    str(target),
                ],
                input=x.astype("<f4", copy=False).tobytes(),
                check=True,
            )
            return target.read_bytes()


def _track(row, duration):
    notes = []
    for p, start, end, v in row["notes"]:
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("A note has a non-finite time")
        start, end = max(0.0, float(start)), min(duration, float(end))
        if end - start >= 0.001 and 0 <= p <= 127 and 0 < v <= 127:
            notes.append([int(p), start, end, int(v)])
    return {
        "id": str(row["id"]),
        "label": str(row["label"]),
        "program": int(row["program"]),
        "ch": int(row["ch"]),
        "notes": sorted(notes, key=lambda n: n[1]),
        "recorded": row.get("audio") is not None,
    }


def write_player(
    path: Path,
    title: str,
    duration: float,
    bpm: float,
    beat0: float,
    tracks: list[dict],
    original: Path,
) -> None:
    """Embed compressed estimates and MIDI renders, without embedding source paths.

    The player is a *local copy of the recording*. Do not publish generated HTML
    unless you have permission to share the source audio.
    """
    path = Path(path)
    duration, bpm, beat0 = float(duration), float(bpm), float(beat0)
    if not all(map(math.isfinite, (duration, bpm, beat0))) or duration <= 0 or bpm <= 0:
        raise ValueError("Expected positive duration and tempo, and a finite beat position")
    rows = [_track(row, duration) for row in tracks]
    # Bound decoded buffer sizes for large multitrack sessions.
    sr = 16000 if (len(rows) + 1) * duration > 3500 else 22050
    length = max(1, round(sr * duration))
    meta = {
        "title": str(title),
        "duration": duration,
        "bpm": bpm,
        "beat0": beat0,
        "sr": sr,
        "tracks": rows,
    }
    # User-supplied titles and track names must never terminate a script element.
    data = json.dumps(meta, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("player.html").read_text(encoding="utf-8")
    head, tail = template.split("<!-- AUDIO -->")
    head = head.replace("__SESSION__", data.replace("<", r"\u003c"))
    path.parent.mkdir(parents=True, exist_ok=True)

    def embed(f, key, x):
        payload = base64.b64encode(_mp3(x, sr)).decode("ascii")
        f.write(f'<script type="application/octet-stream" id="{key}">{payload}</script>\n')

    # Stream each part directly to the output to avoid holding an entire song's
    # worth of uncompressed tracks in memory. Commit only a complete HTML file.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        working = Path(tmp) / "index.html"
        with working.open("w", encoding="utf-8") as f:
            f.write(head)
            reference = _recording(original, sr, length)
            strength = _level(reference, sr)
            trim = min(3.0, 0.20 / strength, 0.91 / max(1e-6, float(np.abs(reference).max())))
            embed(f, "reference", reference * trim)
            del reference
            for i, (row, track) in enumerate(zip(rows, tracks)):
                target = 0.085
                # Percussion is split across multiple MIDI rows; avoid making a
                # lone cymbal as prominent as an entire melodic line.
                if row["ch"] == 9 and all(p >= 42 for p, *_ in row["notes"]):
                    target = 0.042
                if row["recorded"]:
                    stem = _recording(track["audio"], sr, length)
                    stem *= min(trim, 0.91 / max(1e-6, float(np.abs(stem).max())))
                    target = np.clip(_level(stem, sr), 0.033, 0.135)
                    embed(f, f"stem{i}", stem)
                    del stem
                synth = _render(row, sr, length)
                synth *= min(
                    target / _level(synth, sr),
                    0.74 / max(1e-6, float(np.abs(synth).max())),
                )
                embed(f, f"midi{i}", synth)
                del synth
            f.write(tail)
        working.replace(path)
