"""Basic Pitch ONNX frame estimator without TensorFlow or the full Python frontend."""

from __future__ import annotations

import hashlib
import io
import os
import ssl
import tempfile
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import certifi
import numpy as np
import soxr

MODEL_SHA = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
WHEEL_SHA = "738adb503aae7fdfc7d1e1511aa0ce35052315f260a19531ef4c356708425db0"
WHEEL = (
    "https://files.pythonhosted.org/packages/99/0e/3a36d22562daeb0ae3c78ac78da3f8dba96543c5576ed57d4acb8ddbab5b/"
    "basic_pitch-0.4.0-py2.py3-none-any.whl"
)
DEMUCS_SHA = "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"
DEMUCS_FILE = "5c90dfd2-34c22ccb.th"
DEMUCS_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + DEMUCS_FILE


def _check(blob, sha):
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError("Model checksum mismatch. Check the file in POLYTRACK_MODELS.")
    return blob


def model_file(demucs=False):
    folder = Path(os.environ.get("POLYTRACK_MODELS", "~/.cache/polytrack")).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (DEMUCS_FILE if demucs else "nmp.onnx")
    sha = DEMUCS_SHA if demucs else MODEL_SHA
    if target.is_file():
        _check(target.read_bytes(), sha)
        return target
    if os.environ.get("POLYTRACK_OFFLINE") == "1":
        raise FileNotFoundError(f"Offline mode. Missing {target}")
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    with urllib.request.urlopen(
        DEMUCS_URL if demucs else WHEEL, timeout=90, context=context
    ) as response:
        data = response.read(80 << 20)
    if not demucs:
        with zipfile.ZipFile(io.BytesIO(_check(data, WHEEL_SHA))) as z:
            data = z.read("basic_pitch/saved_models/icassp_2022/nmp.onnx")
    _check(data, sha)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
        temp.write(data)
    os.replace(temp.name, target)
    return target


@lru_cache(maxsize=1)
def _net():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_file()), options, providers=["CPUExecutionProvider"])


def basic(x, sr):
    """Return center times in seconds and frame/onset matrices with MIDI bins 21..108."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != 22050:
        x = soxr.resample(x, sr, 22050)
    hop, size, context = 256, 43844, 28
    stride = 172 - 2 * context
    t = np.arange(0, len(x), hop) / 22050
    frames = np.zeros((len(t), 88), dtype=np.float32)
    onsets = np.zeros_like(frames)
    x = np.pad(x, (context * hop, size))
    for start in range(0, len(t), stride):
        y = x[start * hop : start * hop + size]
        if np.max(np.abs(y)) < 1e-5:
            continue
        model = _net()
        pred = model.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {model.get_inputs()[0].name: y[None, :, None]},
        )
        n = min(stride, len(t) - start)
        for dest, block in zip((frames, onsets), pred):
            dest[start : start + n] = block[0, context : context + n]
    return t, frames, onsets
