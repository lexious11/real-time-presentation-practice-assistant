import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from asr_engine import TranscriptEvent  # noqa: E402
from session import Session  # noqa: E402


def ev(kind, seg, text, start=0.0, end=2.0, infer=0.2, lat=0.3, sef=None):
    return TranscriptEvent(kind=kind, segment_id=seg, text=text, audio_start_s=start,
                           audio_end_s=end, audio_dur_s=end - start, infer_s=infer,
                           latency_s=lat, speech_end_to_final_s=sef, wall_time=0.0)


class SessionTests(unittest.TestCase):
    def test_partial_replaced_then_committed(self):
        s = Session()
        s.handle(ev("partial", 1, "halo"))
        s.handle(ev("partial", 1, "halo semua"))
        self.assertEqual(s.display_text(), ("", "halo semua"))
        s.handle(ev("final", 1, "halo semuanya", sef=0.9))
        self.assertEqual(s.display_text(), ("halo semuanya", ""))
        s.handle(ev("partial", 2, "hari ini", start=3, end=4))
        self.assertEqual(s.display_text(), ("halo semuanya", "hari ini"))

    def test_stale_partial_after_final_is_ignored(self):
        s = Session()
        s.handle(ev("final", 1, "selesai"))
        s.handle(ev("partial", 1, "selesai tapi telat"))
        self.assertEqual(s.partial_text, "")

    def test_empty_final_clears_partial(self):
        s = Session()
        s.handle(ev("partial", 1, "noise"))
        s.handle(ev("final", 1, ""))
        self.assertEqual(s.display_text(), ("", ""))
        self.assertEqual(s.finals, [])

    def test_latency_summary_and_save(self):
        s = Session({"model": "base"})
        s.handle(ev("partial", 1, "a", infer=0.2, lat=0.4))
        s.handle(ev("partial", 1, "a b", infer=0.4, lat=0.6))
        s.handle(ev("final", 1, "a b c", infer=0.5, lat=0.7, sef=1.4))
        summ = s.latency_summary()
        self.assertAlmostEqual(summ["partial_latency_mean_s"], 0.5)
        self.assertAlmostEqual(summ["speech_end_to_final_mean_s"], 1.4)
        self.assertAlmostEqual(summ["rtf_max"], 0.25)   # infer 0.5 s / audio 2.0 s
        with tempfile.TemporaryDirectory() as d:
            files = s.save(os.path.join(d, "x"), {"partials": 2})
            self.assertTrue(all(os.path.exists(f) for f in files))
            with open(files[1], encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(data["config"]["model"], "base")
            self.assertEqual(data["speech_stats"]["words"], 3)


if __name__ == "__main__":
    unittest.main()
