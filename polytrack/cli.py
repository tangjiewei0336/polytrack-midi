"""Run the local transcription workflow from a mix, vocal clip or stem folder."""

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import RATE, decode, load_stems, separate
from .export import make_tracks, write_midis
from .vocals import split_audio, trace_voices


def _save(path, x, pad=0):
    with sf.SoundFile(path, "w", samplerate=RATE, channels=x.shape[1], subtype="PCM_24") as f:
        if pad:
            f.write(np.zeros((round(pad * RATE), x.shape[1]), dtype="f"))
        f.write(x)


def run(args, work):
    src = args.input
    if args.stems:
        stems = load_stems(src, args.start, args.duration)
        mix = sum(stems.values())
    else:
        mix = decode(src, args.start, args.duration)
        stems = {"vocals": mix} if args.vocals_only else separate(mix, args.device)
    duration = len(mix) / RATE
    v = stems.get("vocals")
    others = {
        k: x for k, x in stems.items() if k != "vocals" and x.std() > max(1.0e-6, mix.std() * 0.006)
    }
    if args.bpm:
        bpm, beat0 = args.bpm, 0.0
        origin = "manual"
    elif not others:
        bpm, beat0 = 120.0, 0.0
        origin = "fallback"
    else:
        from .instruments import estimate_tempo

        guide = others.get("drums", mix)
        if guide.std() < 0.035 * mix.std():
            guide = mix
        bpm, beat0 = estimate_tempo(guide, RATE)
        origin = "estimated"
    if not math.isfinite(bpm) or not 10 <= bpm <= 400:
        raise ValueError("Choose a tempo between 10 and 400 BPM")
    if args.beat is not None:
        beat0 = args.beat
    beat0 = float(beat0) % (60 / bpm)
    pad = (-beat0) % (60 / bpm)
    if pad < 0.001 or pad > (60 / bpm) - 0.001:
        pad = 0.0
    voices = []
    if v is not None and v.std() > max(1.0e-6, mix.std() * 0.008):
        voices = trace_voices(v, RATE, args.voices, args.sensitivity)
    parts = {}
    if others:
        from .instruments import transcribe_parts

        parts = transcribe_parts(others, RATE, bpm, beat0)
    tracks = make_tracks(voices, parts, duration)
    if not tracks:
        raise ValueError("No pitched or percussive notes passed the thresholds.")
    write_midis(work, tracks, bpm, duration, pad)
    if not args.midi_only:
        wav = work / "audio"
        wav.mkdir()
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            tmp = Path(tmp)
            shared_gain = min(
                1.0,
                0.96
                / max(
                    0.001,
                    float(np.max(abs(mix))),
                    max(float(np.max(abs(x))) for x in stems.values()),
                ),
            )
            if args.player:
                _save(tmp / "mix.wav", mix * shared_gain)

            def save_part(k, x):
                _save(wav / (k + ".wav"), x * shared_gain, pad)
                if args.player and any(row["id"] == k for row in tracks):
                    path = tmp / (k + ".wav")
                    _save(path, x * shared_gain)
                    for row in tracks:
                        if row["id"] == k:
                            row["audio"] = path

            for k, x in stems.items():
                if k != "vocals" or not voices:
                    save_part(k, x)
            if voices:
                for i, voice in enumerate(split_audio(v, RATE, voices), 1):
                    save_part("voice_" + str(i), voice)
            if args.player:
                from .player import write_player

                write_player(
                    work / "listen.html",
                    args.title or src.stem,
                    duration,
                    bpm,
                    beat0,
                    tracks,
                    tmp / "mix.wav",
                )
    meta = dict(
        duration_s=duration,
        excerpt_start_s=args.start,
        bpm=float(bpm),
        tempo_source=origin,
        beat0_s=beat0,
        audio_lead_in_s=pad,
        voice_limit=args.voices,
        sensitivity=args.sensitivity,
        voices=len(voices),
        tracks={r["id"]: len(r["notes"]) for r in tracks},
    )
    (work / "summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True, help="New output folder")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--stems", action="store_true", help="Read named WAV/FLAC stems from a directory"
    )
    group.add_argument(
        "--vocals-only", action="store_true", help="Input is an isolated vocal ensemble"
    )
    p.add_argument(
        "--voices",
        type=int,
        choices=range(1, 7),
        default=4,
        help="Upper bound, not a requested count",
    )
    p.add_argument("--sensitivity", type=float, default=0.5, help="Harmony sensitivity (0..1)")
    p.add_argument("--bpm", type=float)
    p.add_argument(
        "--beat", type=float, help="Known beat position in seconds relative to excerpt start"
    )
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float)
    out = p.add_mutually_exclusive_group()
    out.add_argument("--midi-only", action="store_true", help="Skip WAVs")
    out.add_argument("--player", action="store_true", help="Also create the offline listening desk")
    p.add_argument("--title")
    args = p.parse_args(argv)
    if not 0 <= args.sensitivity <= 1 or any(
        n is not None and not math.isfinite(n)
        for n in (args.beat, args.bpm, args.start, args.duration)
    ):
        p.error("Invalid numeric argument")
    if args.bpm is not None and not 10 <= args.bpm <= 400:
        p.error("Expected --bpm between 10 and 400")
    dest = args.output.resolve()
    if dest.exists():
        p.error(f"Refusing to overwrite {dest}. Choose another output folder.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            run_dir = Path(tmp) / "result"
            run_dir.mkdir()
            meta = run(args, run_dir)
            run_dir.rename(dest)
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        p.exit(1, f"polytrack: {exc}\n")
    print(json.dumps(meta, ensure_ascii=False))
