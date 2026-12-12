"""Deterministic offline tests for timing and polyphonic note decoding."""

import unittest
from unittest.mock import patch

import numpy as np

from polytrack.instruments import estimate_tempo, transcribe_parts


class InstrumentTests(unittest.TestCase):
    sr = 16000

    def pulses(self, bpm, duration, mixed=False):
        samples = np.zeros(round(self.sr * duration), dtype=np.float32)
        t = np.arange(round(self.sr * 0.14)) / self.sr
        rng = np.random.default_rng(19)
        for i, onset in enumerate(np.arange(0.114, duration - 0.15, 60 / bpm)):
            j = round(onset * self.sr)
            if mixed and i % 2:
                x = 0.4 * rng.normal(size=t.shape) + 0.35 * np.sin(2 * np.pi * 220 * t)
            else:
                x = np.sin(2 * np.pi * 71 * t)
            samples[j : j + len(t)] = np.exp(-32 * t) * x
        return samples

    def test_tempo_and_phase(self):
        for expected in [89, 117.5, 164]:
            x = self.pulses(expected, 16)
            bpm, beat = estimate_tempo(np.column_stack((x, x)), self.sr)
            self.assertAlmostEqual(bpm, expected, delta=0.15)
            self.assertAlmostEqual(beat, 0.114, delta=0.024)

    def test_drums_distinguish_body_and_attack(self):
        x = self.pulses(120, 4, mixed=True)
        notes = transcribe_parts({"drums": x}, self.sr, 120, 0.114)
        for i, name in enumerate(("kick", "snare")):
            self.assertEqual([n[0] for n in notes[name]], [36 + i * 2] * 4)
            np.testing.assert_allclose(
                [n[1] for n in notes[name]], np.arange(4) + 0.114 + i / 2, atol=0.03
            )

    def test_bass_repeated_note_and_octave(self):
        sequence = [36, 36, 43, 41, 53, 41, 37, 33]
        x = np.zeros(self.sr * 4, dtype=np.float32)
        t = np.arange(round(self.sr * 0.28)) / self.sr
        for i, n in enumerate(sequence):
            j = round((0.114 + i * 0.5) * self.sr)
            f = 440 * 2 ** ((n - 69) / 12)
            x[j : j + len(t)] = 0.25 * np.sin(2 * np.pi * f * t)
        notes = transcribe_parts({"bass": x}, self.sr, 120, 0.114)["bass"]
        self.assertEqual([n[0] for n in notes], sequence)
        np.testing.assert_allclose([n[1] for n in notes], np.arange(8) / 2 + 0.114, atol=0.04)
        self.assertTrue(all(a[2] <= b[1] for a, b in zip(notes, notes[1:])))

    @patch("polytrack.instruments.basic")
    def test_polyphony_rearticulation_and_registers(self, model):
        # Isolate the note decoder from the model and network.
        frames = np.zeros((100, 88), dtype=np.float32)
        onsets = np.zeros_like(frames)
        for note in (48, 64, 67):
            frames[10:81, note - 21] = 0.78
            onsets[10, note - 21] = 0.86
        onsets[42, 67 - 21] = 0.8
        model.return_value = np.arange(100) / 100, frames, onsets
        x = np.ones(self.sr, dtype=np.float32) * 0.1
        notes = transcribe_parts({"piano": x, "guitar": x}, self.sr, 128, 0)
        self.assertEqual([n[0] for n in notes["piano_low"]], [48])
        self.assertEqual(sorted(n[0] for n in notes["piano_high"]), [64, 67, 67])
        self.assertEqual(sorted(n[0] for n in notes["guitar"]), [48, 64, 67, 67])
        for lane in notes.values():
            self.assertTrue(all(0 <= a < b <= 1 and 0 < v < 128 for _, a, b, v in lane))

    def test_silence_and_invalid_grid(self):
        z = np.zeros(2 * self.sr, dtype=np.float32)
        self.assertEqual(estimate_tempo(z, self.sr), (120.0, 0.0))
        self.assertEqual(transcribe_parts({"piano": z, "bass": z}, self.sr, 110, 0), {})
        with self.assertRaises(ValueError):
            transcribe_parts({}, self.sr, 0, 0)
