"""Offline player tests using a tiny generated signal, never a user recording."""

import base64
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from polytrack import player


class PlayerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.wav = Path(tmp.name) / "recording.wav"
        self.page = Path(tmp.name) / "desk.html"
        # Deliberately opposite-phase stereo; a naive mono downmix would be silent.
        signal = 0.3 * np.sin(np.arange(16000) * 440 * 2 * np.pi / 16000)
        sf.write(self.wav, np.column_stack((signal, -signal)), 16000)

    def test_downmix_and_padding(self):
        audio = player._recording(self.wav, 22050, 22200)
        self.assertEqual(len(audio), 22200)
        self.assertGreater(audio.std(), 0.15)
        self.assertFalse(np.any(audio[22050:]))

    @patch("polytrack.player.find_spec", return_value=None)
    def test_fallback_melody_and_drums(self, _spec):
        for ch, key, program in [
            (0, 69, 73),
            (2, 41, 38),
            (4, 66, 0),
            (9, 36, 0),
            (9, 38, 0),
            (9, 42, 0),
        ]:
            track = {"ch": ch, "program": program, "notes": [[key, 0.2, 0.5, 80]]}
            audio = player._render(track, 16000, 16000)
            self.assertTrue(np.isfinite(audio).all())
            self.assertFalse(np.any(audio[:3200]))
            self.assertGreater(audio[3200:8000].std(), 0.01)
            if key == 69:
                spectrum = np.abs(np.fft.rfft(audio))
                self.assertEqual(spectrum.argmax(), 440)

    @patch("polytrack.player.find_spec", return_value=None)
    def test_safe_self_contained_page(self, _spec):
        text = "和声 </script><script>alert(1)</script>"
        tracks = [
            {
                "id": f"voice_{i}",
                "label": text,
                "program": 52,
                "ch": i,
                "audio": self.wav,
                "notes": [(60 + i * 3, 0.1, 0.9, 92)],
            }
            for i in range(3)
        ]
        tracks.append(
            {
                "id": "kick",
                "label": "鼓",
                "program": 0,
                "ch": 9,
                "audio": None,
                "notes": [(36, 0.2, 1.2, 88)],
            }
        )
        player.write_player(self.page, text, 1, 124, 0.2, tracks, self.wav)
        html = self.page.read_text(encoding="utf-8")
        self.assertNotIn(text, html)
        self.assertNotIn(str(self.wav), html)
        data = json.loads(re.search(r'id="session">(.*?)</script>', html).group(1))
        self.assertEqual(data["title"], text)
        self.assertEqual(len(data["tracks"]), 4)
        self.assertEqual(data["tracks"][-1]["notes"][0][2], 1.0)
        self.assertEqual(data["tracks"][0]["notes"][0][1], 0.1)
        media = dict(
            re.findall(
                r'<script type="application/octet-stream" id="(\w+)">([^<]+)</script>',
                html,
            )
        )
        self.assertEqual(
            set(media),
            {
                "midi0",
                "midi1",
                "midi2",
                "midi3",
                "stem0",
                "stem1",
                "stem2",
                "reference",
            },
        )
        for value in media.values():
            self.assertGreater(len(base64.b64decode(value, validate=True)), 200)

    def test_invalid_input_does_not_replace_destination(self):
        self.page.write_text("still here", encoding="utf-8")
        with self.assertRaises(ValueError):
            player.write_player(self.page, "", 1, 0, 0.2, [], self.wav)
        with (
            patch("polytrack.player._mp3", side_effect=RuntimeError("encoding failed")),
            self.assertRaises(RuntimeError),
        ):
            player.write_player(self.page, "", 1, 120, 0.2, [], self.wav)
        self.assertEqual(self.page.read_text(encoding="utf-8"), "still here")


if __name__ == "__main__":
    unittest.main()
