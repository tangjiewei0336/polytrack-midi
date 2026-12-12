"""Decode sources locally; only model weights are fetched from the network."""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

RATE = 44100
PARTS = ("vocals", "piano", "bass", "drums", "guitar", "other")


def decode(path, start=0.0, duration=None):
    path = Path(path).resolve(strict=True)
    if start < 0 or (duration is not None and duration <= 0):
        raise ValueError("Invalid time range")
    try:
        with sf.SoundFile(path) as inp:
            if inp.channels > 2:
                raise RuntimeError("Use FFmpeg for multichannel downmix")
            inp.seek(min(len(inp), round(start * inp.samplerate)))
            n = -1 if duration is None else round(duration * inp.samplerate)
            x = inp.read(n, dtype="float32", always_2d=True)
            if inp.samplerate != RATE and len(x):
                x = soxr.resample(x, inp.samplerate, RATE)
    except (sf.LibsndfileError, RuntimeError):
        args = ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(start), "-i", str(path)]
        if duration is not None:
            args += ["-t", str(duration)]
        args += ["-map", "0:a:0", "-ar", str(RATE), "-ac", "2", "-f", "f32le", "-"]
        x = np.frombuffer(subprocess.check_output(args), dtype="<f4").reshape(-1, 2).copy()
    if len(x) < RATE // 4 or not np.isfinite(x).all():
        raise ValueError(f"{path.name}: expected at least 0.25 s of finite audio")
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else np.ascontiguousarray(x)


def load_stems(folder, start=0.0, duration=None):
    result = {}
    for name in PARTS:
        paths = [Path(folder) / (name + ext) for ext in (".wav", ".flac")]
        found = [p for p in paths if p.exists()]
        if found:
            result[name] = decode(found[0], start, duration)
    if not result:
        raise ValueError(f"No named stems found in {folder}")
    n = max(len(a) for a in result.values())
    for k, a in result.items():
        if len(a) != n:
            result[k] = np.pad(a, ((0, n - len(a)), (0, 0)))
    return result


def separate(x, device="auto"):
    """Estimate six broad instrument families. The supplied checkpoint is checksum-pinned."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    from .pitch import model_file

    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    torch.set_num_threads(min(6, torch.get_num_threads()))
    model = get_model("5c90dfd2", repo=model_file(True).parent)
    assert model.samplerate == RATE
    waveform = torch.from_numpy(x.T.copy())
    ref = waveform.mean(0)
    center = ref.mean()
    scale = ref.std()
    if scale < 1e-7:
        scale = waveform.std()
    if scale < 1e-7:
        return {k: np.zeros_like(x) for k in PARTS}
    with torch.inference_mode():
        result = apply_model(
            model,
            ((waveform - center) / scale)[None],
            shifts=0,
            overlap=0.35,
            split=True,
            device=device,
            progress=False,
        )[0].cpu()
    # Keep DC out of silence; do not add the mix mean to every stem.
    return {k: (a.T * scale).contiguous().numpy() for k, a in zip(model.sources, result)}
