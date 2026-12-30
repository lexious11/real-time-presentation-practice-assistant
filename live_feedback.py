"""Logika umpan balik langsung untuk GUI(tanpa Tkinter, supaya bisa diuji otomatis).
Isi:
  - pace_from_finals : kecepatan bicara pada jendela waktu terakhir + kategori (lambat/pas/cepat)
  - PauseTracker     : berapa lama pembicara diam sekarang
  - split_fillers    : memecah teks jadi potongan (teks, tag) untuk di-highlight
  - render_chunks    : transkrip lengkap (potongan berwarna + penanda jeda panjang)

PENTING (untuk laporan):
  * Ambang kecepatan di bawah ini adalah ASUMSI/heuristik, bukan standar baku. Sesuaikan
    dengan data latihanmu sendiri dan sebutkan sebagai asumsi di laporan.
  * Jumlah kata dihitung dari keluaran Whisper. Whisper sering menghapus "eee/emm", jadi
    kecepatan bisa sedikit terbaca lebih rendah dari kenyataan -> tampilkan sebagai perkiraan.
"""
from __future__ import annotations

import dataclasses
from typing import Iterable, Optional

from analysis import DISCOURSE_WORDS, HESITATION_RE, TOKEN_RE, tokenize

#Ambang kecepatan(kata/menit, saat bicara). ASUMSI - lihat catatan di atas
PACE_SLOW_WPM = 100.0     #di bawah ini: terlalu lambat
PACE_FAST_WPM = 160.0     #di atas ini: terlalu cepat
PACE_WINDOW_S = 30.0      #jendela: ±30 detik waktu bicara terakhir
PACE_MIN_SPEAKING_S = 5.0  #minimal data sebelum angka ditampilkan
LONG_PAUSE_S = 2.0

TAG_HESITATION = "hes"
TAG_DISCOURSE = "dis"
TAG_PAUSE = "pause"


def _get(f, key):
    return f[key] if isinstance(f, dict) else getattr(f, key)


@dataclasses.dataclass
class PaceReading:
    wpm: Optional[float]        #None = belum cukup data
    label: str                  #"mengukur" | "lambat" | "pas" | "cepat"
    speaking_s: float           #durasi bicara yang dipakai untuk menghitung


def classify_pace(wpm: float, slow: float = PACE_SLOW_WPM, fast: float = PACE_FAST_WPM) -> str:
    if wpm < slow:
        return "lambat"
    if wpm > fast:
        return "cepat"
    return "pas"


def pace_from_finals(finals: Iterable, window_s: float = PACE_WINDOW_S,
                     min_speaking_s: float = PACE_MIN_SPEAKING_S,
                     slow: float = PACE_SLOW_WPM, fast: float = PACE_FAST_WPM) -> PaceReading:
    """Kecepatan dari segmen final terbaru: segmen diambil dari yang paling baru sampai
    total waktu bicara >= window_s. Jeda tidak dihitung (kecepatan SAAT bicara)."""
    segs = []
    for f in finals:
        text = _get(f, "text")
        if text.strip():
            segs.append((len(tokenize(text)), max(0.0, _get(f, "audio_end_s") - _get(f, "audio_start_s"))))
    words = 0
    speaking = 0.0
    for n, dur in reversed(segs):
        words += n
        speaking += dur
        if speaking >= window_s:
            break
    if speaking < min_speaking_s:
        return PaceReading(None, "mengukur", speaking)
    wpm = words / (speaking / 60.0)
    return PaceReading(wpm, classify_pace(wpm, slow, fast), speaking)


class PauseTracker:
    """Lama diam saat ini. Engine baru menandai 'selesai bicara' setelah jeda
    `confirm_delay_s` (silence_end_s = 0.7 dtk), jadi angka ditambah offset itu.
    Hasilnya PERKIRAAN untuk tampilan langsung; hitungan resmi jeda panjang tetap
    dari timestamp audio (analysis.analyze)."""

    def __init__(self, confirm_delay_s: float = 0.7):
        self.confirm_delay_s = confirm_delay_s
        self._has_spoken = False
        self._silent_since: Optional[float] = None

    def reset(self) -> None:
        self._has_spoken = False
        self._silent_since = None

    def update(self, in_speech: bool, now: float) -> float:
        """Kembalikan detik diam saat ini (0 jika sedang bicara / belum pernah bicara)."""
        if in_speech:
            self._has_spoken = True
            self._silent_since = None
            return 0.0
        if not self._has_spoken:
            return 0.0
        if self._silent_since is None:
            self._silent_since = now
        return (now - self._silent_since) + self.confirm_delay_s


#highlight kata pengisi
def split_fillers(text: str) -> list[tuple[str, Optional[str]]]:
    """Pecah `text` menjadi potongan (isi, tag). tag: "hes" (hesitasi), "dis" (kata
    pengisi wacana) atau None. Gabungan semua isi == text asli. Aturan pengenalan sama
    dengan analysis.count_fillers supaya angka di panel dan highlight konsisten."""
    toks = list(TOKEN_RE.finditer(text))
    marks: list[tuple[int, int, str]] = []
    i = 0
    while i < len(toks):
        m = toks[i]
        tok = m.group().lower()
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if tok == "you" and nxt and nxt.group().lower() == "know" and text[m.end():nxt.start()] == " ":
            marks.append((m.start(), nxt.end(), TAG_DISCOURSE))
            i += 2
            continue
        if HESITATION_RE.match(tok):
            marks.append((m.start(), m.end(), TAG_HESITATION))
        elif tok in DISCOURSE_WORDS or tok == "kan":
            marks.append((m.start(), m.end(), TAG_DISCOURSE))
        i += 1

    out: list[tuple[str, Optional[str]]] = []
    pos = 0
    for s, e, tag in marks:
        if s > pos:
            out.append((text[pos:s], None))
        out.append((text[s:e], tag))
        pos = e
    if pos < len(text):
        out.append((text[pos:], None))
    return out


def render_chunks(finals: Iterable, long_pause_s: float = LONG_PAUSE_S) -> list[tuple[str, Optional[str]]]:
    """Transkrip final -> daftar (teks, tag). Antar segmen yang jedanya >= long_pause_s
    disisipkan penanda "[jeda 3,2 dtk]" bertag "pause"."""
    out: list[tuple[str, Optional[str]]] = []
    prev_end: Optional[float] = None
    for f in finals:
        text = _get(f, "text").strip()
        if not text:
            continue
        start, end = _get(f, "audio_start_s"), _get(f, "audio_end_s")
        if out:
            gap = (start - prev_end) if prev_end is not None else 0.0
            if gap >= long_pause_s:
                out.append((f" [jeda {fmt_num(gap)} dtk] ", TAG_PAUSE))
            else:
                out.append((" ", None))
        out.extend(split_fillers(text))
        prev_end = end
    return out


def fmt_num(x: float, nd: int = 1) -> str:
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{x:.{nd}f}".replace(".", ",")
