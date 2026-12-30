"""Evaluasi teknis: WER/CER + latency + RTF pada satu rekaman.

File audio diputar ke engine streaming SAMA seperti mikrofon (potongan 30 ms, dipacu
real-time), sehingga latency yang diukur mencerminkan kondisi aplikasi sungguhan.

Contoh:
    python evaluate.py --audio data/baseline_01.wav --ref data/baseline_01.txt \
        --condition baseline --model base --language id

Hasil ditambahkan ke results/results.csv (satu baris per run) dan contoh kesalahan
ke results/errors_<condition>_<nama-file>.csv untuk tabel analisis error di laporan.

Format audio: WAV PCM 16-bit. Kalau bukan 16 kHz mono, otomatis diubah (atau pakai ffmpeg:
    ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le output.wav
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import re
import statistics
import subprocess
import time
import wave

import numpy as np

from asr_engine import (EnergyVAD, FakeBackend, FasterWhisperBackend, SAMPLE_RATE,
                        StreamingTranscriber, WebRTCVAD)


def load_audio(path: str) -> np.ndarray:
    """Kembalikan int16 mono 16 kHz."""
    try:
        with wave.open(path, "rb") as w:
            if w.getsampwidth() != 2:
                raise ValueError("bukan PCM 16-bit")
            sr, ch = w.getframerate(), w.getnchannels()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
        if sr != SAMPLE_RATE:
            n_out = int(len(data) * SAMPLE_RATE / sr)
            data = np.interp(np.linspace(0, len(data) - 1, n_out),
                             np.arange(len(data)), data.astype(np.float32)).astype(np.int16)
        return data
    except (wave.Error, ValueError, EOFError):
        #fallback ke ffmpeg untuk format lain
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ar", str(SAMPLE_RATE),
             "-ac", "1", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(out, dtype=np.int16)


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def stream_file(audio, backend, vad, realtime=True, **engine_kw):
    events = []
    eng = StreamingTranscriber(backend, vad, on_event=events.append, **engine_kw)
    n = SAMPLE_RATE * 30 // 1000
    t0 = time.monotonic()
    for i in range(0, len(audio), n):
        eng.feed(audio[i:i + n])
        if realtime:
            time.sleep(max(0.0, t0 + (i + n) / SAMPLE_RATE - time.monotonic()))
    #beri ruang hening di akhir supaya kalimat terakhir difinalkan lewat jalur normal
    tail = np.zeros(int(SAMPLE_RATE * 1.0), dtype=np.int16)
    for i in range(0, len(tail), n):
        eng.feed(tail[i:i + n])
        if realtime:
            time.sleep(n / SAMPLE_RATE)
    eng.stop(flush=True)
    return events, eng


def append_row(csv_path: str, row: dict) -> None:
    """Tambah satu baris ke CSV. Jika kolom bertambah, header lama diperluas otomatis
    (baris lama diberi nilai kosong) sehingga tidak perlu menghapus results.csv."""
    rows, fields = [], []
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
    for k in row:
        if k not in fields:
            fields.append(k)
    rows.append(row)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def error_examples(ref_words, hyp_words, alignments):
    rows = []
    for ch in alignments:
        r = " ".join(ref_words[ch.ref_start_idx:ch.ref_end_idx])
        h = " ".join(hyp_words[ch.hyp_start_idx:ch.hyp_end_idx])
        typ = {"equal": "Correct", "substitute": "Substitution",
               "delete": "Deletion", "insert": "Insertion"}[ch.type]
        rows.append((r, h, typ))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--ref", required=True, help="file teks transkrip referensi (ketik manual)")
    ap.add_argument("--condition", default="baseline", help="label kondisi, mis. baseline / noise / mic_laptop")
    ap.add_argument("--backend", choices=["whisper", "fake"], default="whisper",
                    help="'fake' hanya untuk menguji pipeline, hasilnya TIDAK valid")
    ap.add_argument("--model", default="base")
    ap.add_argument("--language", default="id", help="kode bahasa, atau 'auto'")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt", default=None, help="initial prompt Whisper (mis. untuk mempertahankan 'eee')")
    ap.add_argument("--repetition-penalty", type=float, default=1.0, help="1.0 = nonaktif (default final)")
    ap.add_argument("--no-repeat-ngram", type=int, default=0, help="0 = nonaktif (default final)")
    ap.add_argument("--variant", default="", help="label tambahan untuk membedakan run (mis. rp1.0), masuk ke nama file & CSV")
    ap.add_argument("--vad", choices=["webrtc", "energy"], default="webrtc")
    ap.add_argument("--vad-aggressiveness", type=int, default=2)
    ap.add_argument("--interval", type=float, default=1.0, help="interval partial (detik)")
    ap.add_argument("--silence", type=float, default=0.7, help="jeda untuk memfinalkan kalimat (detik)")
    ap.add_argument("--max-segment", type=float, default=15.0, help="panjang maksimum satu segmen (detik)")
    ap.add_argument("--soft-split-after", type=float, default=6.0,
                    help="setelah segmen selama ini, jeda pendek (--soft-silence) sudah memfinalkan. 999 = nonaktif")
    ap.add_argument("--soft-silence", type=float, default=0.3, help="jeda pendek untuk soft split (detik)")
    ap.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True,
                    help="putar audio sesuai kecepatan real-time (wajib agar latency valid)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    audio = load_audio(a.audio)
    dur = len(audio) / SAMPLE_RATE
    ref_raw = open(a.ref, encoding="utf-8").read()

    if a.backend == "fake":
        backend = FakeBackend()
    else:
        lang = None if a.language == "auto" else a.language
        print(f"Memuat model {a.model} ...")
        backend = FasterWhisperBackend(a.model, lang, a.device, initial_prompt=a.prompt,
                                       repetition_penalty=a.repetition_penalty,
                                       no_repeat_ngram_size=a.no_repeat_ngram)
    vad = WebRTCVAD(a.vad_aggressiveness) if a.vad == "webrtc" else EnergyVAD()

    print(f"Memutar {dur:.1f} dtk audio ({'real-time' if a.realtime else 'dipercepat — latency TIDAK valid'}) ...")
    events, eng = stream_file(audio, backend, vad, a.realtime,
                              partial_interval_s=a.interval, silence_end_s=a.silence,
                              max_segment_s=a.max_segment, soft_split_after_s=a.soft_split_after,
                              soft_silence_s=a.soft_silence)

    finals = sorted((e for e in events if e.kind == "final"), key=lambda e: e.audio_start_s)
    partials = [e for e in events if e.kind == "partial"]
    hyp = normalize(" ".join(e.text for e in finals))
    ref = normalize(ref_raw)

    import jiwer
    out = jiwer.process_words(ref, hyp) if hyp else None
    n_ref = len(ref.split())
    if out is None:   #hipotesis kosong: semua kata referensi = deletion
        wer, S, D, I, H = 1.0, 0, n_ref, 0, 0
        cer = 1.0
        aligns = []
    else:
        wer, S, D, I, H = out.wer, out.substitutions, out.deletions, out.insertions, out.hits
        cer = jiwer.cer(ref, hyp)
        aligns = error_examples(ref.split(), hyp.split(), out.alignments[0])

    p_lat = [e.latency_s for e in partials]
    f_lat = [e.speech_end_to_final_s for e in finals if e.speech_end_to_final_s is not None]
    infer_total = sum(e.infer_s for e in events)
    st = eng.stats()
    row = {
        "audio": os.path.basename(a.audio), "condition": a.condition,
        "backend": backend.name, "variant": a.variant,
        "rep_penalty": a.repetition_penalty, "no_repeat_ngram": a.no_repeat_ngram,
        "silence_s": a.silence, "max_segment_s": a.max_segment,
        "soft_split_after_s": a.soft_split_after, "soft_silence_s": a.soft_silence,
        "language": a.language, "duration_s": round(dur, 1),
        "ref_words": n_ref, "WER": round(wer, 4), "CER": round(cer, 4),
        "S": S, "D": D, "I": I, "hits": H,
        "partial_latency_mean_s": round(statistics.mean(p_lat), 3) if p_lat else "",
        "partial_latency_p95_s": round(pct(p_lat, 0.95), 3) if p_lat else "",
        "speech_end_to_final_mean_s": round(statistics.mean(f_lat), 3) if f_lat else "",
        "RTF": round(infer_total / dur, 3) if dur else "",
        "partials": st["partials"], "busy_skips": st["busy_skips"], "partials_dropped": st["partials_dropped"],
        "finals": st["finals"], "realtime_paced": a.realtime,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    csv_path = os.path.join(a.out, "results.csv")
    append_row(csv_path, row)

    stem = os.path.splitext(os.path.basename(a.audio))[0]
    tag = backend.name.replace("/", "-") + (f"_{a.variant}" if a.variant else "")  #antar model/varian tidak saling menimpa
    err_path = os.path.join(a.out, f"errors_{a.condition}_{stem}_{tag}.csv")
    with open(err_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Reference", "System Output", "Error Type"])
        w.writerows(aligns)
    with open(os.path.join(a.out, f"hyp_{a.condition}_{stem}_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write(hyp + "\n")
    #Log semua event (termasuk final KOSONG dan catatan filter) untuk diagnosis kata yang hilang
    ev_path = os.path.join(a.out, f"events_{a.condition}_{stem}_{tag}.jsonl")
    with open(ev_path, "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(dataclasses.asdict(e), ensure_ascii=False) + "\n")

    print("\n=== HASIL ===")
    for k, v in row.items():
        print(f"{k:28s} {v}")
    bad = [r for r in aligns if r[2] != "Correct"][:15]
    if bad:
        print("\nContoh kesalahan (maks 15):")
        for r, h, t in bad:
            print(f"  [{t:12s}] ref='{r}'  sys='{h}'")
    if not a.realtime:
        print("\nPERINGATAN: mode dipercepat — nilai latency tidak valid untuk laporan.")
    if a.backend == "fake":
        print("\nPERINGATAN: backend 'fake' — angka WER ini tidak bermakna.")
    print(f"\nTersimpan: {csv_path}, {err_path}")


if __name__ == "__main__":
    main()
