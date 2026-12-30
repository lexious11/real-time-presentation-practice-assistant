"""Rekam suara dari mikrofon ke WAV 16 kHz mono 16-bit(format yang dibaca evaluate.py).
    python record.py --list-devices
    python record.py --out data/baseline_01.wav --device-index 1
Tekan Ctrl+C untuk berhenti merekam atau pakai --seconds 90.
"""
import argparse
import sys
import time
import wave

import numpy as np

SAMPLE_RATE = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="file tujuan, mis. data/baseline_01.wav")
    ap.add_argument("--device-index", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=None, help="berhenti otomatis setelah N detik")
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args()

    import sounddevice as sd

    if a.list_devices:
        print(sd.query_devices())
        return
    if not a.out:
        ap.error("--out wajib diisi")

    chunks = []
    state = {"level": 0.0}

    def cb(indata, frames, time_info, status):
        c = indata[:, 0].copy()
        chunks.append(c)
        state["level"] = float(np.sqrt(np.mean(c.astype(np.float32) ** 2))) / 32768.0

    info = sd.query_devices(a.device_index, "input")
    print(f"Mikrofon: {info['name']}")
    for n in (3, 2, 1):
        print(f"Mulai dalam {n} ...", flush=True)
        time.sleep(1)
    print("REKAM! Bicara sekarang. Ctrl+C untuk berhenti.\n")

    start = time.time()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                        blocksize=SAMPLE_RATE // 10, device=a.device_index, callback=cb):
        try:
            while a.seconds is None or time.time() - start < a.seconds:
                bar = "#" * min(40, int(state["level"] * 400))
                sys.stdout.write(f"\r{time.time() - start:5.1f} dtk  |{bar:<40}|")
                sys.stdout.flush()
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass

    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    peak = int(np.abs(audio).max()) if len(audio) else 0
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(audio.tobytes())
    print(f"\n\nTersimpan: {a.out}  ({len(audio) / SAMPLE_RATE:.1f} dtk)")
    if peak < 1500:
        print("PERINGATAN: sinyal sangat kecil. Mikrofon salah pilih atau volume terlalu rendah.")
    elif peak > 32000:
        print("PERINGATAN: sinyal terpotong (clipping). Jauhkan mikrofon atau turunkan volume input.")


if __name__ == "__main__":
    main()
