"""Perkiraan SNR(rasio sinyal ke noise) untuk dokumentasi kondisi eksperimen noise.

    python snr.py --speech data/baseline_01.wav --noise data/noise_only.wav
    python snr.py --speech data/baseline_01.wav --noisy data/noise_01.wav --noise data/noise_only.wav

- speech : rekaman bersih (baseline) -> level ucapan (hanya frame yang aktif bicara)
- noise  : rekaman noise saja (mikrofon & posisi sama) -> level noise
- noisy  : (opsional) rekaman ucapan + noise, untuk membandingkan level totalnya

Ini PERKIRAAN kasar(bukan pengukuran laboratorium), cukup untuk melaporkan bahwa kondisi
noise berada di sekitar N dB di bawah level ucapan.
"""
import argparse
import wave

import numpy as np

FRAME = 480  # 30 ms @ 16 kHz


def load(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2, "butuh WAV 16-bit"
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    assert sr == 16000, f"sample rate {sr}, harusnya 16000 (rekam dengan record.py)"
    return x


def frame_rms(x):
    n = len(x) // FRAME
    f = x[:n * FRAME].reshape(n, FRAME)
    return np.sqrt(np.mean(f ** 2, axis=1))


def db(v):
    return 20 * np.log10(max(float(v), 1e-9))


def speech_level(x, floor_rms):
    r = frame_rms(x)
    active = r[r > max(2.0 * floor_rms, 1e-4)]       #frame yang jelas di atas lantai noise
    if len(active) == 0:
        raise SystemExit("Tidak ada frame ucapan yang terdeteksi. Cek rekamannya.")
    return float(np.sqrt(np.mean(active ** 2))), len(active) / len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", required=True, help="rekaman ucapan bersih (baseline)")
    ap.add_argument("--noise", required=True, help="rekaman noise saja")
    ap.add_argument("--noisy", help="rekaman ucapan + noise (opsional)")
    a = ap.parse_args()

    noise = load(a.noise)
    n_rms = float(np.sqrt(np.mean(noise ** 2)))
    s_rms, frac = speech_level(load(a.speech), n_rms)
    print(f"Level noise saja        : {db(n_rms):6.1f} dBFS")
    print(f"Level ucapan (aktif)    : {db(s_rms):6.1f} dBFS  ({frac * 100:.0f}% frame aktif)")
    print(f"Perkiraan SNR           : {db(s_rms) - db(n_rms):6.1f} dB")
    if a.noisy:
        y = load(a.noisy)
        ys_rms, _ = speech_level(y, n_rms)
        print(f"Level ucapan+noise      : {db(ys_rms):6.1f} dBFS (frame aktif pada rekaman noisy)")
        print(f"Perubahan level ucapan  : {db(ys_rms) - db(s_rms):+6.1f} dB (positif = kamu bicara lebih keras / noise ikut masuk)")
    print("\nCatatan: perkiraan kasar. Tulis jarak/volume sumber noise dan posisi mikrofon di laporan.")


if __name__ == "__main__":
    main()
