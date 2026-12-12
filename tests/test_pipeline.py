import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf

from bench.evaluate import scores
from bench.synthetic import synth
from polytrack.cli import main
from polytrack.export import make_tracks, write_midis
from polytrack.lines import order_lines
from polytrack.pitch import model_file
from polytrack.vocals import split_audio, trace_voices


class PipelineTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)

    def test_pitch_and_assignment_are_distinct_metrics(self):
        ref = np.array([[55, 64], [57, 62]])
        hyp = np.array([[55, 64], [62, 57]])
        self.assertEqual(scores(ref, hyp)["set_f1"], 1.0)
        self.assertEqual(scores(ref, hyp)["line_f1"], 0.5)

    def test_recover_swapped_registers_and_gaps(self):
        lines = [
            [(72, 0.0, 0.5, 70), (59, 0.5, 1.0, 75), (76, 1.0, 1.5, 70)],
            [(60, 0.0, 0.5, 90), (74, 0.5, 1.0, 72)],
        ]
        ordered = order_lines(lines, 150, 0.01)
        self.assertEqual([[n[0] for n in row] for row in ordered], [[72, 74, 76], [60, 59]])

    def test_masks_are_additive_and_finite_at_chunk_edges(self):
        sr = 16000
        rng = np.random.default_rng(873)
        x = rng.normal(0, 0.1, (sr * 4 + 1, 2)).astype("f")
        y = split_audio(x, sr, [[(69, 0.2, 3.88, 90)], [(62, 0, 2.0, 90)]])
        np.testing.assert_allclose(sum(y), x, atol=4e-6)
        self.assertGreater(np.std(y[1][:sr]), 0.01)

    def test_stereo_unison_and_invalid_voice_limit(self):
        x = np.zeros((22050, 2), "f")
        self.assertFalse(trace_voices(x, 22050))
        with self.assertRaises(ValueError):
            trace_voices(x, 22050, 0)

    def test_model_offline_and_integrity(self):
        with patch.dict(os.environ, POLYTRACK_MODELS=str(self.root), POLYTRACK_OFFLINE="1"):
            with self.assertRaises(FileNotFoundError):
                model_file()
            (self.root / "nmp.onnx").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                model_file()

    def test_midi_timing_channels_and_duplicate_keys(self):
        events = [(60, 0.15, 0.6, 90), (60, 0.15, 0.5, 80), (60, 0.51, 0.65, 77)]
        tracks = make_tracks([events, [(64, 0.15, 0.6, 80)]], {"kick": [(36, 0.4, 0.5, 100)]}, 0.9)
        write_midis(self.root, tracks, 125, 0.9, 0.127)
        m = mido.MidiFile(self.root / "arrangement.mid")
        self.assertEqual(len(m.tracks), 4)
        self.assertAlmostEqual(m.length, 1.027, places=3)
        self.assertEqual([e.channel for e in m.tracks[-1] if e.type == "note_on"], [9])
        self.assertEqual(len(tracks[0]["notes"]), 2)
        self.assertAlmostEqual(next(e.time for e in m if e.type == "note_on"), 0.15, places=3)
        self.assertEqual(len(list((self.root / "parts").glob("*.mid"))), 3)

    def test_cli_does_not_overwrite_or_publish_partial_results(self):
        source = self.root / "quiet.wav"
        sf.write(source, np.zeros(44100), 44100)
        dest = self.root / "output"
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main([str(source), "--vocals-only", "-o", str(dest)])
            self.assertFalse(dest.exists())
            dest.mkdir()
            (dest / "test").write_text("intact")
            with self.assertRaises(SystemExit):
                main([str(source), "--vocals-only", "-o", str(dest)])
        self.assertEqual((dest / "test").read_text(), "intact")

    @unittest.skipUnless(
        os.environ.get("POLYTRACK_TEST_MODEL") == "1", "Set POLYTRACK_TEST_MODEL=1 to run inference"
    )
    def test_auto_voice_count_and_export(self):
        t, y, _ = synth(
            [
                (69, 71, 72, 74, 76, 74, 72, 71),
                (64, 67, 67, 69, 67, 65, 64, 62),
                (60, 62, 64, 65, 60, 62, 60, 59),
                (45, 43, 48, 50, 48, 46, 45, 43),
            ]
        )
        for i in (1, 2, 3, 4):
            source = self.root / "mix.wav"
            sf.write(source, y[:i].sum(0), 22050)
            dest = self.root / f"result-{i}"
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(source), "--vocals-only", "--bpm", "125", "-o", str(dest)])
            meta = json.loads((dest / "summary.json").read_text())
            self.assertEqual(meta["voices"], i)
            self.assertEqual(len(list((dest / "audio").glob("voice_*.wav"))), i)
            self.assertEqual(len(mido.MidiFile(dest / "arrangement.mid").tracks), i + 1)
            for s in range(i):
                got = sf.info(dest / "audio" / f"voice_{s + 1}.wav")
                self.assertEqual(got.frames, len(t) * 2)
