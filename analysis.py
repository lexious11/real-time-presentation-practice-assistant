"""Analisis kebiasaan bicara dari segmen final: kecepatan, kata pengisi, jeda panjang.

PENTING: ini heuristik sederhana. Whisper sering MENGHAPUS "eee"/"umm" dari transkrip,
jadi jumlah hesitasi yang terdeteksi bisa lebih rendah dari kenyataan. Ukur sendiri
akurasinya (hitung manual di satu rekaman) dan laporkan sebagai keterbatasan.
"""
from __future__ import annotations

import collections
import dataclasses
import re
from typing import Iterable

TOKEN_RE = re.compile(r"[a-zA-Z']+")

# Hesitasi (bunyi pengisi): eee, ehm, umm, anu, hmm, ...
HESITATION_RE = re.compile(r"^(e+h*m*|h?m+|u+m+h*|u+h+|a+h+m*|er+m?|an+u+h*)$")

# Kata pengisi wacana (kata nyata yang sering dipakai sebagai pengisi). Sesuaikan sendiri.
DISCOURSE_WORDS = {
    "jadi", "kayak", "kayaknya", "gitu", "nah", "terus", "pokoknya",
    "like", "basically", "actually", "literally",
}
DISCOURSE_PHRASES = [r"\byou know\b", r"\bkan\b"]  # frasa/kata tambahan; ubah sesuai kebutuhan


@dataclasses.dataclass
class SpeechStats:
    segments: int
    words: int
    speaking_s: float
    elapsed_s: float
    wpm_speaking: float            # kata/menit hanya saat bicara
    wpm_overall: float             # kata/menit termasuk jeda
    hesitations: dict
    discourse: dict
    long_pauses: int
    long_pause_total_s: float
    pause_threshold_s: float

    @property
    def filler_total(self) -> int:
        return sum(self.hesitations.values()) + sum(self.discourse.values())


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def count_fillers(text: str) -> tuple[collections.Counter, collections.Counter]:
    hes, dis = collections.Counter(), collections.Counter()
    for tok in tokenize(text):
        if HESITATION_RE.match(tok):
            hes[tok] += 1
        elif tok in DISCOURSE_WORDS:
            dis[tok] += 1
    low = text.lower()
    for pat in DISCOURSE_PHRASES:
        n = len(re.findall(pat, low))
        if n:
            dis[pat.replace("\\b", "")] += n
    return hes, dis


def analyze(finals: Iterable, long_pause_s: float = 2.0) -> SpeechStats:
    """`finals`: objek/dict berisi text, audio_start_s, audio_end_s (urut waktu)."""
    segs = []
    for f in finals:
        g = (lambda k: f[k]) if isinstance(f, dict) else (lambda k: getattr(f, k))
        if g("text").strip():
            segs.append((g("text"), g("audio_start_s"), g("audio_end_s")))
    if not segs:
        return SpeechStats(0, 0, 0.0, 0.0, 0.0, 0.0, {}, {}, 0, 0.0, long_pause_s)

    words = sum(len(tokenize(t)) for t, _, _ in segs)
    speaking = sum(max(0.0, e - s) for _, s, e in segs)
    elapsed = max(segs[-1][2] - segs[0][1], 1e-6)

    hes, dis = collections.Counter(), collections.Counter()
    for t, _, _ in segs:
        h, d = count_fillers(t)
        hes.update(h)
        dis.update(d)

    pauses = [b[1] - a[2] for a, b in zip(segs, segs[1:])]
    long_ps = [p for p in pauses if p >= long_pause_s]

    return SpeechStats(
        segments=len(segs), words=words, speaking_s=speaking, elapsed_s=elapsed,
        wpm_speaking=words / (speaking / 60) if speaking > 0 else 0.0,
        wpm_overall=words / (elapsed / 60),
        hesitations=dict(hes), discourse=dict(dis),
        long_pauses=len(long_ps), long_pause_total_s=sum(long_ps),
        pause_threshold_s=long_pause_s)


def format_stats(st: SpeechStats) -> str:
    if st.words == 0:
        return "Belum ada data."
    fmt = lambda d: ", ".join(f"{k}×{v}" for k, v in sorted(d.items(), key=lambda x: -x[1])) or "-"
    return (
        f"Kata: {st.words}   Durasi: {st.elapsed_s:.0f} dtk\n"
        f"Kecepatan: {st.wpm_speaking:.0f} kata/menit (saat bicara), "
        f"{st.wpm_overall:.0f} (termasuk jeda)\n"
        f"Hesitasi: {fmt(st.hesitations)}\n"
        f"Kata pengisi: {fmt(st.discourse)}\n"
        f"Jeda ≥ {st.pause_threshold_s:.0f} dtk: {st.long_pauses}x "
        f"(total {st.long_pause_total_s:.1f} dtk)"
    )
