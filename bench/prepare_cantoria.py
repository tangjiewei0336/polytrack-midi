"""Build reproducible SATB vocal mixtures from the Cantoría dataset, version 1.0.0.

Helena Cuesta & Emilia Gómez. https://doi.org/10.5281/zenodo.5878677
CC BY-NC 4.0. For research, cite Helena Cuesta (2022), Data-driven Pitch
Content Description of Choral Singing Recordings, UPF, doi:10.5281/zenodo.6389642.
Do not commit the generated audio, reference data or download cache.
"""

import argparse
import io
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import numpy as np
import soundfile as sf
from scipy.signal import correlate

# ID, approximate start (rounded to a pYIN frame), excerpt duration in seconds.
CLIPS = {
    "HCB": (1, 24),  # Hoy comamos y bebamos
    "YSM": (2, 29),  # Yo me soy la morenica
    "VBP": (8, 24),  # Virgen Bendita sin par
    "EJB2": (1, 24),  # El Jubilate, part 2
}
SR, HOP = 44100, 512


def build(song, source, out, organ=False):
    offset, seconds = CLIPS[song]
    start = round(offset * SR / HOP) * HOP
    samples = seconds * SR
    voices, pitch = [], []
    for role in "SATB":
        name = "Cantoria_" + song + "_" + role
        x, sr = sf.read(source / (name + ".wav"), start=start, frames=samples)
        if x.shape != (samples,) or sr != SR:
            raise ValueError(f"Unexpected audio for {name}")
        refs = np.loadtxt(source / (name + ".csv"), delimiter=",")
        frame = np.rint(refs[:, 0] * SR).astype(int)
        keep = (frame >= start) & (frame < start + samples)
        if not np.array_equal(frame[keep] - start, np.arange(0, samples, HOP)):
            raise ValueError(f"Unexpected pYIN grid for {name}")
        voices.append(x)
        pitch.append(np.maximum(refs[keep, 1], 0.0))
    # A single gain preserves recorded balance and exact additivity.
    matrix = np.array(voices)
    matrix *= 0.90 / max(np.abs(matrix).max(), np.abs(matrix.sum(axis=0)).max())
    clip = out / song.lower()
    clip.mkdir(parents=True, exist_ok=True)
    for i, x in enumerate(matrix, 1):
        sf.write(clip / f"s{i}.wav", x, SR, subtype="FLOAT")
    sf.write(clip / "mix.wav", matrix.sum(axis=0), SR, subtype="FLOAT")
    if organ:
        # This is the dataset's own mix, not a fifth isolated source.
        # Correct small export offsets relative to the isolated tracks.
        # The quartet's alignment is estimated without consulting pitch labels.
        margin = SR // 20
        x, sr = sf.read(
            source / f"Cantoria_{song}_MixOrgan.wav",
            start=start - margin,
            frames=samples + 2 * margin,
        )
        if x.shape != (samples + 2 * margin,) or sr != SR:
            raise ValueError(f"Unexpected organ mix for {song}")
        cross = correlate(x, matrix.sum(axis=0), mode="valid", method="fft")
        index = int(np.argmax(np.abs(cross)))
        print(f"{song} organ mix delay: {index - margin} samples")
        sf.write(clip / "organ_mix.wav", x[index : index + samples], SR, subtype="FLOAT")
    times = np.arange(0, samples, HOP) / SR
    np.savetxt(
        clip / "f0.csv",
        np.column_stack([times, *pitch]),
        fmt="%.9f",
        delimiter=",",
        header="time,s1,s2,s3,s4",
        comments="",
    )
    print(f"{song} {start / SR:.6f}–{(start + samples) / SR:.6f}s  {len(times)} pYIN frames")


URL = "https://zenodo.org/records/5878677/files/CantoriaDataset_v1.0.0.zip"
ARCHIVE_SIZE = 863202573
TAIL_SHA256 = "8bd32bcb6f2080ffc23bfd0870007d470314753d27b873e11cb486f4303b7be8"


def download(start, stop, cache):
    """Request a bounded range. Never fall back to fetching the whole archive."""
    # Write to a seekable file so curl can discard incomplete data on retry.
    with TemporaryDirectory(dir=cache) as tmp:
        target = Path(tmp) / "chunk"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--max-time",
                "75",
                "--max-filesize",
                str(stop - start),
                "--range",
                f"{start}-{stop - 1}",
                "--output",
                str(target),
                URL,
            ],
            check=True,
        )
        result = target.read_bytes()
    if len(result) != stop - start:
        raise OSError("Zenodo did not deliver the requested archive range")
    return result


class PartialArchive(io.RawIOBase):
    """Fetch one entry at a time. zipfile handles decoding and CRCs."""

    def __init__(self, cache):
        self.cache = cache
        self.position = 0
        self.base = ARCHIVE_SIZE - 65536
        file = cache / "cantoria-index.bin"
        self.data = file.read_bytes() if file.exists() else download(self.base, ARCHIVE_SIZE, cache)
        if sha256(self.data).hexdigest() != TAIL_SHA256:
            raise OSError("Unexpected index for Cantoría 1.0.0")
        if not file.exists():
            file.write_bytes(self.data)

    def select(self, info):
        self.base = info.header_offset
        # Leave room for the local header, filename and extended attributes.
        stop = self.base + info.compress_size + 512
        step = 512 * 1024

        def part(start):
            return download(start, min(start + step, stop), self.cache)

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.data = b"".join(pool.map(part, range(self.base, stop, step)))

    def seek(self, offset, whence=0):
        self.position = (0, self.position, ARCHIVE_SIZE)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            size = ARCHIVE_SIZE - self.position
        i = self.position - self.base
        if i < 0 or i + size > len(self.data):
            raise ValueError("ZIP read outside the selected entry")
        self.position += size
        return self.data[i : i + size]


def prepare(out, songs, archive=None, organ=False):
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    src = archive or PartialArchive(cache)
    with zipfile.ZipFile(src) as z:
        for song in songs:
            members = [
                f"{folder}/Cantoria_{song}_{role}.{ext}"
                for role in "SATB"
                for folder, ext in (("F0_pyin", "csv"), ("Audio", "wav"))
            ]
            if organ:
                members.append(f"Audio/Cantoria_{song}_MixOrgan.wav")
            for member in members:
                info = z.getinfo(member)
                target = cache / Path(member).name
                if target.exists() and crc32(target.read_bytes()) == info.CRC:
                    continue
                if isinstance(src, PartialArchive):
                    src.select(info)
                target.write_bytes(z.read(info))
            build(song, cache, out, organ)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Directory outside the repository")
    parser.add_argument("--songs", nargs="+", choices=CLIPS, default=list(CLIPS))
    parser.add_argument("--archive", type=Path, help="Use a local Cantoría v1.0.0 ZIP offline")
    parser.add_argument(
        "--organ", action="store_true", help="Also extract the published SATB + organ mixes"
    )
    args = parser.parse_args()
    prepare(args.out, args.songs, args.archive, args.organ)
