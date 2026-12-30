import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analysis import analyze, count_fillers, tokenize  # noqa: E402


class AnalysisTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Halo, apa kabar?"), ["halo", "apa", "kabar"])

    def test_hesitations_and_discourse(self):
        hes, dis = count_fillers("Eee jadi kita eeee akan bahas, ehm, anu, kayak gitu. Um like you know")
        self.assertEqual(hes["eee"], 1)
        self.assertEqual(hes["eeee"], 1)
        self.assertEqual(hes["ehm"], 1)
        self.assertEqual(hes["um"], 1)
        self.assertEqual(hes["anu"], 1)
        self.assertEqual(dis["jadi"], 1)
        self.assertEqual(dis["kayak"], 1)
        self.assertEqual(dis["gitu"], 1)
        self.assertEqual(dis["like"], 1)
        self.assertEqual(dis["you know"], 1)

    def test_variants_whisper_produces(self):
        hes, _ = count_fillers("anuh ummm em emm ehm eee hmm ah")
        self.assertEqual(sum(hes.values()), 8)

    def test_real_words_not_flagged(self):
        hes, _ = count_fillers("Emas amat enak hari ini umat manusia error")
        self.assertEqual(sum(hes.values()), 0)

    def test_wpm_and_pauses(self):
        segs = [
            {"text": " ".join(["kata"] * 30), "audio_start_s": 0.0, "audio_end_s": 12.0},
            {"text": " ".join(["kata"] * 30), "audio_start_s": 15.0, "audio_end_s": 27.0},
        ]
        st = analyze(segs, long_pause_s=2.0)
        self.assertEqual(st.words, 60)
        self.assertAlmostEqual(st.wpm_speaking, 150.0)           # 60 kata / 24 dtk
        self.assertAlmostEqual(st.wpm_overall, 60 / (27 / 60))   # termasuk jeda 3 dtk
        self.assertEqual(st.long_pauses, 1)
        self.assertAlmostEqual(st.long_pause_total_s, 3.0)

    def test_empty(self):
        st = analyze([])
        self.assertEqual(st.words, 0)


if __name__ == "__main__":
    unittest.main()
