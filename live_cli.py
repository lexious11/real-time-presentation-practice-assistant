"""Versi terminal (tanpa GUI) untuk mengecek mikrofon + model + latency dengan cepat.

    python live_cli.py --list-devices
    python live_cli.py --model base --language id
Tekan Ctrl+C untuk berhenti.
"""
import argparse
import sys
import time

from asr_engine import FasterWhisperBackend, SAMPLE_RATE, StreamingTranscriber, WebRTCVAD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base")
    ap.add_argument("--language", default="id")
    ap.add_argument("--device-index", type=int, default=None, help="indeks mikrofon (lihat --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--silence", type=float, default=0.7)
    a = ap.parse_args()

    import sounddevice as sd

    if a.list_devices:
        print(sd.query_devices())
        return

    lang = None if a.language == "auto" else a.language
    print(f"Memuat model {a.model} ...", flush=True)
    backend = FasterWhisperBackend(a.model, lang, initial_prompt=a.prompt)

    def on_event(ev):
        tag = "FINAL  " if ev.kind == "final" else "partial"
        sys.stdout.write(f"\r\033[K[{tag}] {ev.text}   (latency {ev.latency_s:.2f}s, RTF {ev.rtf:.2f})")
        if ev.kind == "final":
            sys.stdout.write("\n")
        sys.stdout.flush()

    eng = StreamingTranscriber(backend, WebRTCVAD(2), on_event=on_event,
                               partial_interval_s=a.interval, silence_end_s=a.silence)
    print("Mulai bicara... (Ctrl+C untuk berhenti)")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                        blocksize=SAMPLE_RATE * 30 // 1000, device=a.device_index,
                        callback=lambda indata, *_: eng.feed(indata[:, 0].copy())):
        try:
            while True:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
    eng.stop(flush=True)
    print("\n", eng.stats())


if __name__ == "__main__":
    main()
