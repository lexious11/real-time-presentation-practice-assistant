import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analysis import count_fillers  # noqa: E402
from live_feedback import (PauseTracker, classify_pace, fmt_num, pace_from_finals,  # noqa: E402
                           render_chunks, split_fillers)


def seg(words, start, end):
    return {"text": " ".join(["kata"] * words), "audio_start_s": start, "audio_end_s": end}


class PaceTests(unittest.TestCase):
    def test_not_enough_data(self):
        r = pace_from_finals([seg(10, 0, 3)])           # 3 dtk bicara < 5 dtk
        self.assertIsNone(r.wpm)
        self.assertEqual(r.label, "mengukur")

    def test_empty(self):
        self.assertEqual(pace_from_finals([]).label, "mengukur")

    def test_wpm_value_and_label(self):
        r = pace_from_finals([seg(20, 0, 10)])           # 20 kata / 10 dtk = 120 wpm
        self.assertAlmostEqual(r.wpm, 120.0)
        self.assertEqual(r.label, "pas")

    def test_slow_and_fast(self):
        self.assertEqual(pace_from_finals([seg(10, 0, 10)]).label, "lambat")   # 60 wpm
        self.assertEqual(pace_from_finals([seg(40, 0, 10)]).label, "cepat")    # 240 wpm

    def test_boundaries(self):
        self.assertEqual(classify_pace(100.0), "pas")
        self.assertEqual(classify_pace(160.0), "pas")
        self.assertEqual(classify_pace(99.9), "lambat")
        self.assertEqual(classify_pace(160.1), "cepat")

    def test_window_uses_latest_segments_only(self):
        old = seg(100, 0, 20)                 # 300 wpm, harus diabaikan
        recent = [seg(20, 30, 40), seg(20, 41, 51), seg(20, 52, 62)]   # 120 wpm, 30 dtk
        r = pace_from_finals([old] + recent, window_s=30.0)
        self.assertAlmostEqual(r.wpm, 120.0)
        self.assertAlmostEqual(r.speaking_s, 30.0)

    def test_pause_not_counted(self):
        # dua segmen 10 dtk dipisah jeda 20 dtk: tetap 120 wpm
        r = pace_from_finals([seg(20, 0, 10), seg(20, 30, 40)], window_s=30.0)
        self.assertAlmostEqual(r.wpm, 120.0)

    def test_empty_text_segments_ignored(self):
        r = pace_from_finals([{"text": "  ", "audio_start_s": 0, "audio_end_s": 9}, seg(20, 10, 20)])
        self.assertAlmostEqual(r.wpm, 120.0)


class PauseTrackerTests(unittest.TestCase):
    def test_zero_before_first_speech(self):
        p = PauseTracker()
        self.assertEqual(p.update(False, 0.0), 0.0)
        self.assertEqual(p.update(False, 5.0), 0.0)

    def test_counts_silence_after_speech(self):
        p = PauseTracker(confirm_delay_s=0.7)
        p.update(True, 1.0)
        self.assertAlmostEqual(p.update(False, 2.0), 0.7)      # baru terdeteksi diam
        self.assertAlmostEqual(p.update(False, 4.5), 3.2)      # 2,5 dtk + 0,7

    def test_resets_when_speaking_again(self):
        p = PauseTracker()
        p.update(True, 0.0)
        p.update(False, 1.0)
        self.assertEqual(p.update(True, 3.0), 0.0)
        self.assertAlmostEqual(p.update(False, 4.0), 0.7)

    def test_reset(self):
        p = PauseTracker()
        p.update(True, 0.0)
        p.reset()
        self.assertEqual(p.update(False, 9.0), 0.0)


class HighlightTests(unittest.TestCase):
    def test_chunks_reassemble_to_original(self):
        text = "Eee, jadi kita, ehm, bahas anu you know kayak gitu. Bukan kan?"
        chunks = split_fillers(text)
        self.assertEqual("".join(c for c, _ in chunks), text)

    def test_tags(self):
        chunks = dict((c, t) for c, t in split_fillers("Eee jadi saya bicara you know"))
        self.assertEqual(chunks["Eee"], "hes")
        self.assertEqual(chunks["jadi"], "dis")
        self.assertEqual(chunks["you know"], "dis")

    def test_real_words_not_highlighted(self):
        for chunk, tag in split_fillers("Emas amat enak hari ini umat manusia error"):
            self.assertIsNone(tag, chunk)

    def test_bukan_is_not_kan(self):
        self.assertTrue(all(t is None for _, t in split_fillers("Bukan itu maksudnya")))

    def test_consistent_with_count_fillers(self):
        for text in ["Eee jadi kita eeee akan bahas, ehm, anu, kayak gitu. Um like you know",
                     "anuh ummm em emm ehm eee hmm ah",
                     "Nah, terus kan pokoknya basically gitu",
                     "Halo semuanya selamat pagi"]:
            hes, dis = count_fillers(text)
            marked = [t for _, t in split_fillers(text) if t]
            self.assertEqual(len(marked), sum(hes.values()) + sum(dis.values()), text)
            self.assertEqual(marked.count("hes"), sum(hes.values()), text)


class RenderTests(unittest.TestCase):
    def test_pause_marker_inserted(self):
        finals = [{"text": "halo semua", "audio_start_s": 0.0, "audio_end_s": 2.0},
                  {"text": "lanjut ya", "audio_start_s": 5.2, "audio_end_s": 7.0}]
        chunks = render_chunks(finals, long_pause_s=2.0)
        pauses = [c for c, t in chunks if t == "pause"]
        self.assertEqual(len(pauses), 1)
        self.assertIn("3,2", pauses[0])

    def test_short_gap_has_no_marker(self):
        finals = [{"text": "halo", "audio_start_s": 0.0, "audio_end_s": 2.0},
                  {"text": "dunia", "audio_start_s": 3.0, "audio_end_s": 4.0}]
        chunks = render_chunks(finals)
        self.assertFalse(any(t == "pause" for _, t in chunks))
        self.assertEqual("".join(c for c, _ in chunks), "halo dunia")

    def test_empty_segments_skipped(self):
        finals = [{"text": "", "audio_start_s": 0, "audio_end_s": 1},
                  {"text": "halo", "audio_start_s": 2, "audio_end_s": 3}]
        self.assertEqual("".join(c for c, _ in render_chunks(finals)), "halo")

    def test_fmt_num(self):
        self.assertEqual(fmt_num(3.25), "3,2")
        self.assertEqual(fmt_num(12.0, 0), "12")


if __name__ == "__main__":
    unittest.main()
