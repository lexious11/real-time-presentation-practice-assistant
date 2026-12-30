"""Engine streaming ASR lokal (real-time).

Alur:
    audio chunk (dari mikrofon / file)
        -> dipotong jadi frame 30 ms
        -> VAD (ada suara bicara atau tidak)
        -> buffer segmen ucapan
        -> setiap `partial_interval_s` detik: transkripsi sementara (partial)
        -> saat jeda >= `silence_end_s`: transkripsi akhir (final) lalu buffer dikosongkan

Inference berjalan di thread terpisah supaya penangkapan audio tidak pernah
terblokir oleh model.

Definisi latency yang dicatat (penting untuk laporan):
    infer_s               waktu proses model untuk satu job
    latency_s             waktu dari job dibuat (audio terakhir diterima) sampai teks
                          keluar = antre + inference. Belum termasuk buffer driver
                          mikrofon dan jeda antar update (partial_interval_s).
    speech_end_to_final_s (hanya final) waktu dari frame suara terakhir sampai teks
                          final keluar = silence_end_s + latency_s.
    RTF                   infer_s / audio_dur_s. Harus < 1 agar bisa mengikuti real-time.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import re
import threading
import time
from typing import Callable, Optional

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  #480 sampel


# Event
@dataclasses.dataclass
class TranscriptEvent:
    kind: str                      #"partial" | "final"
    segment_id: int
    text: str
    audio_start_s: float           #awal segmen (waktu stream)
    audio_end_s: float             #akhir audio yang ikut ditranskripsi
    audio_dur_s: float
    infer_s: float
    latency_s: float
    speech_end_to_final_s: Optional[float]
    wall_time: float               #time.time() saat event keluar (untuk log)
    error: Optional[str] = None
    note: Optional[str] = None     #diagnosis: segmen yang dibuang filter, dsb.

    @property
    def rtf(self) -> float:
        return self.infer_s / self.audio_dur_s if self.audio_dur_s > 0 else 0.0


@dataclasses.dataclass
class _Job:
    kind: str
    segment_id: int
    audio: np.ndarray              #float32, -1..1
    start_s: float
    end_s: float
    created_at: float              #time.monotonic()
    speech_end_at: Optional[float] = None


# VAD
class WebRTCVAD:
    """VAD WebRTC (ringan, tanpa GPU). aggressiveness 0-3, makin tinggi makin ketat."""

    def __init__(self, aggressiveness: int = 2):
        import webrtcvad  #paket: webrtcvad-wheels

        self._vad = webrtcvad.Vad(aggressiveness)

    def is_speech(self, frame: np.ndarray) -> bool:
        return self._vad.is_speech(frame.tobytes(), SAMPLE_RATE)


class EnergyVAD:
    """VAD sederhana berbasis energi (RMS). Dipakai untuk pengujian / pembanding."""

    def __init__(self, threshold_rms: float = 500.0):
        self.threshold = threshold_rms

    def is_speech(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        return rms > self.threshold


#Backend ASR
_REPEAT_RE = re.compile(r"\b([\w']+)(?:[\s-]+\1\b){3,}", re.IGNORECASE | re.UNICODE)


def collapse_repeats(text: str) -> str:
    """Ringkas loop halusinasi Whisper ("bener bener bener ..." -> "bener")."""
    return _REPEAT_RE.sub(r"\1", text)


class ASRBackend:
    name = "base"

    def transcribe(self, audio: np.ndarray) -> str:  #audio float32 16 kHz mono
        raise NotImplementedError


class FasterWhisperBackend(ASRBackend):
    """Whisper lokal lewat faster-whisper (CTranslate2). Tidak memakai API eksternal."""

    def __init__(self, model_size: str = "base", language: Optional[str] = "id",
                 device: str = "auto", compute_type: Optional[str] = None,
                 initial_prompt: Optional[str] = None, cpu_threads: int = 0,
                 repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0):
        from faster_whisper import WhisperModel

        if compute_type is None:
            compute_type = "float16" if device == "cuda" else "int8"
        self.name = f"faster-whisper/{model_size}"
        self.language = language          # None = deteksi otomatis (lebih lambat, kurang stabil)
        self.initial_prompt = initial_prompt
        self.repetition_penalty = repetition_penalty      # 1.0 = nonaktif
        self.no_repeat_ngram_size = no_repeat_ngram_size  # 0 = nonaktif
        self.last_note: Optional[str] = None
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type,
                                  cpu_threads=cpu_threads)

    def transcribe(self, audio: np.ndarray) -> str:
        dur = len(audio) / SAMPLE_RATE
        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=1,                       # greedy: lebih cepat untuk real-time
            temperature=0.0,
            condition_on_previous_text=False,  # kurangi halusinasi berantai
            without_timestamps=True,
            no_speech_threshold=0.6,
            initial_prompt=self.initial_prompt,
            vad_filter=False,                  # VAD sudah ditangani engine
            repetition_penalty=self.repetition_penalty,    # lawan loop "bener bener ..."
            no_repeat_ngram_size=self.no_repeat_ngram_size,
            max_new_tokens=int(dur * 12) + 16,  # batas keras: loop tidak bisa jalan tanpa akhir
        )
        parts, notes = [], []
        for seg in segments:
            # buang segmen yang kemungkinan besar hanya noise/halusinasi
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                notes.append(f"drop:no_speech(p={seg.no_speech_prob:.2f},lp={seg.avg_logprob:.2f})")
                continue
            if seg.compression_ratio > 2.4:    # teks sangat repetitif = halusinasi
                notes.append(f"drop:compression({seg.compression_ratio:.2f})")
                continue
            parts.append(seg.text.strip())
        raw = " ".join(p for p in parts if p)
        text = collapse_repeats(raw).strip()
        if text != raw.strip():
            notes.append("collapsed_repeats")
        self.last_note = "; ".join(notes) or None
        return text


class FakeBackend(ASRBackend):
    """Backend palsu untuk menguji logika streaming tanpa model. BUKAN untuk eksperimen."""

    name = "fake"

    def __init__(self, delay_s: float = 0.0, words_per_s: float = 2.5):
        self.delay_s = delay_s
        self.words_per_s = words_per_s
        self.calls = 0

    def transcribe(self, audio: np.ndarray) -> str:
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        n = int(len(audio) / SAMPLE_RATE * self.words_per_s)
        return " ".join(f"kata{i}" for i in range(n))


# Engine streaming
class StreamingTranscriber:
    def __init__(self, backend: ASRBackend, vad,
                 on_event: Optional[Callable[[TranscriptEvent], None]] = None,
                 partial_interval_s: float = 1.0,
                 silence_end_s: float = 0.7,
                 max_segment_s: float = 15.0,
                 soft_split_after_s: float = 6.0,
                 soft_silence_s: float = 0.3,
                 min_partial_s: float = 0.6,
                 min_final_s: float = 0.3,
                 preroll_s: float = 0.3,
                 tail_keep_s: float = 0.2,
                 start_frames: int = 3,
                 log_path: Optional[str] = None):
        self.backend = backend
        self.vad = vad
        self.on_event = on_event
        self.partial_interval_s = partial_interval_s
        self.silence_end_s = silence_end_s
        self.max_segment_s = max_segment_s
        #Setelah segmen lebih panjang dari soft_split_after_s, jeda sependek soft_silence_s
        #sudah cukup untuk memfinalkan. Mencegah segmen "kepanjangan" yang dipotong paksa
        #di tengah kata/kalimat pada ucapan lancar (mis. membaca naskah).
        self.soft_split_after_s = soft_split_after_s
        self.soft_silence_s = soft_silence_s
        self.min_partial_s = min_partial_s
        self.min_final_s = min_final_s
        self.tail_keep_frames = int(tail_keep_s * 1000 / FRAME_MS)
        self.start_frames = start_frames

        self._preroll = collections.deque(maxlen=int(preroll_s * 1000 / FRAME_MS) + start_frames)
        self._carry = np.zeros(0, dtype=np.int16)
        self._frames_seen = 0
        self._in_speech = False
        self._seg: list = []
        self._seg_start_s = 0.0
        self._seg_id = 0
        self._speech_run = 0
        self._speech_frames = 0          #jumlah frame bersuara di segmen berjalan
        self._silence_frames = 0
        self._last_partial_s = 0.0
        self._last_speech_at = 0.0

        self._jobs: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self._stopping = False
        self._counts = {"partials": 0, "partials_dropped": 0, "busy_skips": 0, "finals": 0}
        self._inflight = False           #True saat worker sedang memproses job
        self._skip_counted = False
        self._log = open(log_path, "a", encoding="utf-8") if log_path else None
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    #API publik
    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def stream_time_s(self) -> float:
        return self._frames_seen * FRAME_MS / 1000

    def stats(self) -> dict:
        return dict(self._counts)

    def feed(self, chunk: np.ndarray) -> None:
        """Masukkan audio mono 16 kHz (int16 atau float32 -1..1). Ukuran chunk bebas."""
        if chunk.dtype != np.int16:
            chunk = (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
        buf = np.concatenate([self._carry, chunk]) if len(self._carry) else chunk
        n_frames = len(buf) // FRAME_SAMPLES
        for i in range(n_frames):
            self._process_frame(buf[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES])
        self._carry = buf[n_frames * FRAME_SAMPLES:].copy()

    def stop(self, flush: bool = True) -> None:
        """Hentikan engine. flush=True: kalimat terakhir yang belum selesai tetap diproses."""
        if flush and self._in_speech and self._seg:
            self._finalize(time.monotonic(), reason="stop")
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        self._worker.join()
        if self._log:
            self._log.close()
            self._log = None

    #State machine
    def _process_frame(self, frame: np.ndarray) -> None:
        self._frames_seen += 1
        t_end = self._frames_seen * FRAME_MS / 1000
        now = time.monotonic()
        speech = self.vad.is_speech(frame)

        if not self._in_speech:
            self._preroll.append(frame)
            self._speech_run = self._speech_run + 1 if speech else 0
            if self._speech_run >= self.start_frames:
                self._in_speech = True
                self._seg = list(self._preroll)
                self._preroll.clear()
                self._seg_start_s = t_end - len(self._seg) * FRAME_MS / 1000
                self._seg_id += 1
                self._silence_frames = 0
                self._speech_frames = self._speech_run
                self._last_partial_s = t_end
                self._last_speech_at = now
            return

        self._seg.append(frame)
        if speech:
            self._silence_frames = 0
            self._speech_frames += 1
            self._last_speech_at = now
        else:
            self._silence_frames += 1

        seg_dur = len(self._seg) * FRAME_MS / 1000
        need_silence = (self.silence_end_s if seg_dur < self.soft_split_after_s
                        else min(self.silence_end_s, self.soft_silence_s))
        if self._silence_frames * FRAME_MS / 1000 >= need_silence:
            self._finalize(now, reason="silence")
        elif seg_dur >= self.max_segment_s:
            self._finalize(now, reason="max_len")
        elif (t_end - self._last_partial_s >= self.partial_interval_s
              and seg_dur >= self.min_partial_s):
            # Backpressure: partial baru HANYA dikirim kalau worker sedang menganggur.
            # Kalau model lebih lambat dari interval, partial dilewati (bukan ditumpuk),
            # sehingga final tidak antre di belakang tumpukan partial.
            with self._cv:
                busy = self._inflight or bool(self._jobs)
            if busy:
                if not self._skip_counted:
                    self._counts["busy_skips"] += 1
                    self._skip_counted = True
            else:
                self._skip_counted = False
                self._last_partial_s = t_end
                self._submit(_Job("partial", self._seg_id, self._snapshot(self._seg),
                                  self._seg_start_s, self._seg_start_s + seg_dur, now))

    def _finalize(self, now: float, reason: str) -> None:
        frames = self._seg
        if reason == "silence":
            trim = max(0, self._silence_frames - self.tail_keep_frames)
            frames = frames[:len(frames) - trim] if trim else frames
        dur = len(frames) * FRAME_MS / 1000
        #min_final_s dihitung dari durasi SUARA aktual (bukan preroll/ekor hening)
        if self._speech_frames * FRAME_MS / 1000 >= self.min_final_s:
            self._submit(_Job("final", self._seg_id, self._snapshot(frames),
                              self._seg_start_s, self._seg_start_s + dur, now,
                              speech_end_at=self._last_speech_at))
        t_end = self._frames_seen * FRAME_MS / 1000
        self._seg = []
        self._silence_frames = 0
        self._speech_frames = 0
        if reason == "max_len":          #ucapan masih berlanjut: mulai segmen baru
            self._seg_id += 1
            self._seg_start_s = t_end
            self._last_partial_s = t_end
        else:
            self._in_speech = False
            self._speech_run = 0
            self._preroll.clear()

    @staticmethod
    def _snapshot(frames: list) -> np.ndarray:
        return np.concatenate(frames).astype(np.float32) / 32768.0

    #Worker inference
    def _submit(self, job: _Job) -> None:
        with self._cv:
            self._jobs.append(job)
            self._cv.notify()

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                while not self._jobs and not self._stopping:
                    self._cv.wait()
                if not self._jobs:
                    return
                job = self._jobs.popleft()
                # partial yang sudah usang (ada job lebih baru) dibuang agar tidak menumpuk
                if job.kind == "partial" and any(j.segment_id >= job.segment_id for j in self._jobs):
                    self._counts["partials_dropped"] += 1
                    continue
                self._inflight = True

            t0 = time.monotonic()
            error = None
            try:
                text = self.backend.transcribe(job.audio)
            except Exception as exc:  # jangan matikan worker karena satu error
                text, error = "", f"{type(exc).__name__}: {exc}"
            done = time.monotonic()

            ev = TranscriptEvent(
                kind=job.kind, segment_id=job.segment_id, text=text,
                audio_start_s=job.start_s, audio_end_s=job.end_s,
                audio_dur_s=len(job.audio) / SAMPLE_RATE,
                infer_s=done - t0, latency_s=done - job.created_at,
                speech_end_to_final_s=(done - job.speech_end_at) if job.speech_end_at else None,
                wall_time=time.time(), error=error,
                note=getattr(self.backend, "last_note", None))
            self._counts["partials" if job.kind == "partial" else "finals"] += 1
            self._emit(ev)
            self._inflight = False

    def _emit(self, ev: TranscriptEvent) -> None:
        if self._log:
            self._log.write(json.dumps(dataclasses.asdict(ev), ensure_ascii=False) + "\n")
            self._log.flush()
        if self.on_event:
            self.on_event(ev)
