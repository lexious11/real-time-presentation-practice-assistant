"""Uji logika streaming engine dengan audio sintetis dan backend palsu.

Jalankan:  python -m unittest discover -s tests -v
Catatan: ini menguji LOGIKA (VAD, segmentasi, partial/final, latency), bukan akurasi Whisper.
"""
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from asr_engine import (EnergyVAD, FakeBackend, StreamingTranscriber,  # noqa: E402
                        SAMPLE_RATE, WebRTCVAD, collapse_repeats)


def tone(seconds, amp=8000, f=220):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.int16)


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.int16)


def run_stream(audio, backend, realtime=False, chunk_ms=30, **kw):
    events = []
    eng = StreamingTranscriber(backend, EnergyVAD(500), on_event=events.append, **kw)
    n = SAMPLE_RATE * chunk_ms // 1000
    start = time.monotonic()
    for i in range(0, len(audio), n):
        eng.feed(audio[i:i + n])
        if realtime:
            target = start + (i + n) / SAMPLE_RATE
            time.sleep(max(0, target - time.monotonic()))
    eng.stop()
    return events, eng


class EngineTests(unittest.TestCase):
    def test_two_utterances_give_two_finals(self):
        audio = np.concatenate([silence(0.5), tone(2.0), silence(1.2), tone(1.5), silence(1.2)])
        events, _ = run_stream(audio, FakeBackend())
        finals = [e for e in events if e.kind == "final"]
        self.assertEqual(len(finals), 2)
        self.assertAlmostEqual(finals[0].audio_dur_s, 2.0 + 0.3 + 0.2, delta=0.45)  # preroll + ekor
        self.assertLess(finals[0].audio_start_s, finals[1].audio_start_s)
        self.assertGreater(finals[1].audio_start_s - finals[0].audio_end_s, 0.5)

    def test_partials_appear_before_final(self):
        audio = np.concatenate([silence(0.3), tone(3.5), silence(1.0)])
        # real-time: partial hanya dikirim saat worker menganggur, jadi audio harus dipacu
        events, _ = run_stream(audio, FakeBackend(), realtime=True)
        kinds = [e.kind for e in events]
        self.assertIn("partial", kinds)
        self.assertEqual(kinds[-1], "final")
        self.assertLess(kinds.index("partial"), kinds.index("final"))
        partials = [e for e in events if e.kind == "partial"]
        # partial makin panjang seiring ucapan berlanjut
        self.assertGreater(len(partials[-1].text), len(partials[0].text))

    def test_pure_silence_produces_nothing(self):
        events, _ = run_stream(silence(3.0), FakeBackend())
        self.assertEqual(events, [])

    def test_short_click_is_ignored(self):
        audio = np.concatenate([silence(1.0), tone(0.06), silence(1.5)])
        events, _ = run_stream(audio, FakeBackend())
        self.assertEqual([e for e in events if e.kind == "final"], [])

    def test_long_speech_is_split_at_max_segment(self):
        audio = np.concatenate([tone(7.0), silence(1.0)])
        events, _ = run_stream(audio, FakeBackend(), max_segment_s=3.0)
        finals = [e for e in events if e.kind == "final"]
        self.assertGreaterEqual(len(finals), 2)
        self.assertTrue(all(f.audio_dur_s <= 3.2 for f in finals))
        self.assertEqual(len({f.segment_id for f in finals}), len(finals))

    def test_arbitrary_chunk_sizes(self):
        audio = np.concatenate([silence(0.5), tone(2.0), silence(1.2)])
        e1, _ = run_stream(audio, FakeBackend(), chunk_ms=30)
        e2, _ = run_stream(audio, FakeBackend(), chunk_ms=47)   # bukan kelipatan frame
        self.assertEqual(len([e for e in e1 if e.kind == "final"]),
                         len([e for e in e2 if e.kind == "final"]))

    def test_stop_flushes_unfinished_sentence(self):
        audio = np.concatenate([silence(0.3), tone(1.5)])      # berhenti saat masih bicara
        events, _ = run_stream(audio, FakeBackend())
        self.assertEqual(len([e for e in events if e.kind == "final"]), 1)

    def test_slow_backend_skips_partials_but_keeps_final(self):
        audio = np.concatenate([tone(6.0), silence(1.0)])
        events, eng = run_stream(audio, FakeBackend(delay_s=0.5), realtime=False)
        finals = [e for e in events if e.kind == "final"]
        self.assertEqual(len(finals), 1)
        self.assertGreater(eng.stats()["busy_skips"], 0)

    def test_busy_worker_never_builds_a_partial_backlog(self):
        # model lambat (0.4 dtk) vs interval 1 dtk di audio real-time: partial tidak boleh menumpuk
        audio = np.concatenate([tone(4.0), silence(1.0)])
        events, eng = run_stream(audio, FakeBackend(delay_s=1.5), realtime=True)
        self.assertEqual(eng.stats()["partials_dropped"], 0)
        final = [e for e in events if e.kind == "final"][0]
        # final hanya menunggu job yang sedang berjalan (<=1.5 dtk) + inference sendiri (1.5 dtk)
        self.assertLess(final.latency_s, 3.3)

    def test_latency_is_recorded_in_realtime_mode(self):
        audio = np.concatenate([silence(0.3), tone(3.0), silence(1.0)])
        events, _ = run_stream(audio, FakeBackend(delay_s=0.05), realtime=True)
        partials = [e for e in events if e.kind == "partial"]
        self.assertTrue(partials)
        for e in partials:
            self.assertGreaterEqual(e.infer_s, 0.04)   # toleransi resolusi timer Windows (~15 ms)
            self.assertLess(e.latency_s, 0.5)
        final = [e for e in events if e.kind == "final"][0]
        self.assertGreaterEqual(final.speech_end_to_final_s, 0.7)   # >= silence_end_s

    def test_backend_error_does_not_kill_worker(self):
        class Boom(FakeBackend):
            def transcribe(self, audio):
                if self.calls == 0:
                    self.calls += 1
                    raise RuntimeError("boom")
                return super().transcribe(audio)

        audio = np.concatenate([tone(2.5), silence(1.0), tone(1.5), silence(1.0)])
        events, _ = run_stream(audio, Boom())
        self.assertTrue(any(e.error for e in events))
        self.assertTrue(any(e.kind == "final" and e.text for e in events))


class SoftSplitTests(unittest.TestCase):
    def _fluent(self):
        # ucapan lancar: jeda antar-frasa hanya 0.35 dtk (< silence_end_s 0.7)
        return np.concatenate([tone(5.0), silence(0.35), tone(5.0), silence(0.35),
                               tone(5.0), silence(1.2)])

    def test_soft_split_cuts_at_short_pause_instead_of_hard_limit(self):
        events, _ = run_stream(self._fluent(), FakeBackend())      # default: soft split aktif
        finals = [e for e in events if e.kind == "final"]
        self.assertEqual(len(finals), 2)
        self.assertTrue(all(f.audio_dur_s < 14.0 for f in finals))  # tidak ada potongan paksa 15 dtk

    def test_without_soft_split_fluent_speech_hits_hard_limit(self):
        events, _ = run_stream(self._fluent(), FakeBackend(), soft_split_after_s=999)
        finals = [e for e in events if e.kind == "final"]
        self.assertTrue(any(abs(f.audio_dur_s - 15.0) < 0.1 for f in finals))

    def test_short_pause_does_not_split_short_segments(self):
        audio = np.concatenate([tone(2.0), silence(0.35), tone(2.0), silence(1.2)])
        events, _ = run_stream(audio, FakeBackend())
        self.assertEqual(len([e for e in events if e.kind == "final"]), 1)


class CollapseRepeatsTests(unittest.TestCase):
    def test_collapses_loops_but_keeps_normal_text(self):
        self.assertEqual(collapse_repeats("bener bener bener bener bener bener"), "bener")
        self.assertEqual(collapse_repeats("bener-bener bener bener bener bener dan itu"), "bener dan itu")
        self.assertEqual(collapse_repeats("nyeo nyeo nyeo nyeo nyeo nyeo ok"), "nyeo ok")
        self.assertEqual(collapse_repeats("bener bener sekali"), "bener bener sekali")  # pengulangan wajar
        self.assertEqual(collapse_repeats("saya saya mau pergi"), "saya saya mau pergi")


class VADApiTests(unittest.TestCase):
    def test_webrtcvad_works_on_30ms_frames(self):
        vad = WebRTCVAD(2)
        self.assertFalse(vad.is_speech(np.zeros(480, dtype=np.int16)))


if __name__ == "__main__":
    unittest.main()
