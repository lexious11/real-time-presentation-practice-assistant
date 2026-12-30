import csv
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from asr_engine import EnergyVAD, FakeBackend, StreamingTranscriber, SAMPLE_RATE  # noqa: E402
from evaluate import append_row  # noqa: E402


class AppendRowTests(unittest.TestCase):
    def test_new_columns_extend_header_and_keep_old_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "r.csv")
            append_row(p, {"audio": "a.wav", "WER": 0.3})
            append_row(p, {"audio": "b.wav", "WER": 0.2, "variant": "rp1.0"})
            with open(p, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["audio"], "a.wav")
            self.assertEqual(rows[0]["variant"], "")          # baris lama dikosongkan
            self.assertEqual(rows[1]["variant"], "rp1.0")


class NoteTests(unittest.TestCase):
    def test_backend_note_is_attached_to_events(self):
        class Noted(FakeBackend):
            def transcribe(self, audio):
                self.last_note = "drop:compression(2.90)"
                return super().transcribe(audio)

        events = []
        eng = StreamingTranscriber(Noted(), EnergyVAD(500), on_event=events.append)
        t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
        audio = np.concatenate([(8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16),
                                np.zeros(SAMPLE_RATE, dtype=np.int16)])
        for i in range(0, len(audio), 480):
            eng.feed(audio[i:i + 480])
        eng.stop()
        self.assertTrue(events)
        self.assertTrue(all(e.note == "drop:compression(2.90)" for e in events))


if __name__ == "__main__":
    unittest.main()
