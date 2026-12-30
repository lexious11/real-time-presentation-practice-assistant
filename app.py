"""GUI latihan presentasi dengan transkripsi real-time (Tkinter, tema terang).

Jalankan:  python app.py

Mesin ASR (asr_engine.py) TIDAK diubah oleh tampilan ini. Semua logika umpan balik ada di
live_feedback.py (bisa diuji tanpa GUI); tema dan widget ada di ui_theme.py.
"""
from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

import ui_theme as th
from asr_engine import FasterWhisperBackend, SAMPLE_RATE, StreamingTranscriber, WebRTCVAD
from live_feedback import (LONG_PAUSE_S, PACE_FAST_WPM, PACE_MIN_SPEAKING_S, PACE_SLOW_WPM,
                           PACE_WINDOW_S, PauseTracker, fmt_num, pace_from_finals, render_chunks)
from session import Session

MODELS = ["tiny", "base", "small"]
LANGS = {"Indonesia": "id", "English": "en", "Auto-detect": None}
SESSIONS_DIR = "sessions"
# Prompt untuk membuat Whisper mempertahankan bunyi "eee/emm". EKSPERIMENTAL: ubah
# DEFAULT_KEEP_FILLERS ke True hanya setelah kamu memverifikasi (lihat README).
FILLER_PROMPT = "Eee, emm, anu, jadi, kayak, nah, terus."
DEFAULT_KEEP_FILLERS = False

# label kategori kecepatan -> (teks, latar, huruf)
PACE_CHIPS = {
    "mengukur": ("Mengukur…", "#E8ECF1", "#4B5563"),
    "lambat": ("Terlalu lambat", "#FBE7B5", "#7A5600"),
    "pas": ("Pas", "#D5F2E3", "#1B7A4E"),
    "cepat": ("Terlalu cepat", "#FBD9D5", "#9B2C22"),
}


def list_input_devices():
    import sounddevice as sd
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((f"{i}: {d['name']}", i))
    return out


def fmt_clock(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Latihan Presentasi — Real-Time Speech Recognition")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1180, sw - 60), min(700, sh - 90)       # muat di layar laptop kecil
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2 - 20)}")
        root.minsize(960, 600)
        self.family = th.pick_font_family(root)
        th.apply_style(root, self.family)

        self.ui_q: queue.Queue = queue.Queue()
        self.engine = None
        self.session = None
        self.stream = None
        self.backend = None
        self.backend_key = None
        self.base_path = None
        self.level = 0.0
        self.overflows = 0
        self.running = False
        self.pause = PauseTracker(confirm_delay_s=0.7)   # = silence_end_s engine
        self._t0 = None
        self._t_end = None
        self._words = 0

        self._build_ui()
        self.root.after(100, self._poll)

    # ---- UI --------------------------------------------------------------- #
    def _build_ui(self):
        fam = self.family
        self._build_header(fam)
        tk.Frame(self.root, bg=th.BORDER, height=1).pack(fill="x")

        # footer & kontrol dipack lebih dulu (side=bottom) agar badan mengisi sisa ruang
        footer = tk.Frame(self.root, bg=th.BG)
        footer.pack(side="bottom", fill="x", padx=20, pady=(0, 8))
        self.lat_var = tk.StringVar(value="Detail teknis: -")
        tk.Label(footer, textvariable=self.lat_var, bg=th.BG, fg=th.MUTED, font=(fam, 9),
                 anchor="w").pack(fill="x")
        self.info_var = tk.StringVar(value="")
        self.info_label = tk.Label(footer, textvariable=self.info_var, bg=th.BG, fg=th.MUTED, font=(fam, 9),
                                   anchor="w", justify="left", wraplength=1100)   # dipack saat ada isi
        self._build_controls(fam)

        body = tk.Frame(self.root, bg=th.BG)
        body.pack(fill="both", expand=True, padx=16, pady=(8, 6))
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0, minsize=360)
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=th.BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = tk.Frame(body, bg=th.BG)
        right.grid(row=0, column=1, sticky="nsew")
        self._build_left(left, fam)
        self._build_right(right, fam)

    def _build_header(self, fam):
        header = tk.Frame(self.root, bg=th.CARD)
        header.pack(fill="x")
        left = tk.Frame(header, bg=th.CARD)
        left.pack(side="left", padx=20, pady=8)
        tk.Label(left, text="Latihan Presentasi", bg=th.CARD, fg=th.TEXT,
                 font=(fam, 17, "bold")).pack(anchor="w")
        tk.Label(left, text="Bicara, lihat transkrip langsung, lalu perbaiki tempo dan kata pengisimu",
                 bg=th.CARD, fg=th.MUTED, font=(fam, 10)).pack(anchor="w")
        right = tk.Frame(header, bg=th.CARD)
        right.pack(side="right", padx=20)
        self.pill = th.Pill(right, fam)
        self.pill.pack(side="right")
        self.clock_var = tk.StringVar(value="00:00  ·  0 kata")
        tk.Label(right, textvariable=self.clock_var, bg=th.CARD, fg=th.MUTED,
                 font=(fam, 11)).pack(side="right", padx=16)

    def _build_controls(self, fam):
        tk.Frame(self.root, bg=th.BORDER, height=1).pack(side="bottom", fill="x")
        bar = tk.Frame(self.root, bg=th.CARD)
        bar.pack(side="bottom", fill="x")
        inner = tk.Frame(bar, bg=th.CARD)
        inner.pack(fill="x", padx=20, pady=10)
        self.btn_start = ttk.Button(inner, text="▶  Mulai", style="Primary.TButton", command=self.start)
        self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(inner, text="■  Selesai", style="Danger.TButton", command=self.stop,
                                   state="disabled")
        self.btn_stop.pack(side="left", padx=10)
        self.level_bar = ttk.Progressbar(inner, length=170, maximum=100, style="Level.Horizontal.TProgressbar")
        self.level_bar.pack(side="right")
        tk.Label(inner, text="Level mikrofon", bg=th.CARD, fg=th.MUTED, font=(fam, 9)).pack(side="right", padx=8)

    def _build_left(self, parent, fam):
        # --- pengaturan (disembunyikan saat sesi berjalan) ---
        self.settings_card = th.Card(parent, "Pengaturan", fam)
        self.settings_card.pack(fill="x", pady=(0, 10))
        s = self.settings_card.body
        ttk.Label(s, text="Model", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.model_var = tk.StringVar(value="base")
        ttk.Combobox(s, textvariable=self.model_var, values=MODELS, width=9,
                     state="readonly").grid(row=0, column=1, padx=(6, 18), pady=2)
        ttk.Label(s, text="Bahasa", style="Card.TLabel").grid(row=0, column=2, sticky="w")
        self.lang_var = tk.StringVar(value="Indonesia")
        ttk.Combobox(s, textvariable=self.lang_var, values=list(LANGS), width=13,
                     state="readonly").grid(row=0, column=3, padx=6, pady=2)
        ttk.Label(s, text="Mikrofon", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        try:
            self.devices = list_input_devices()
        except Exception as exc:  # PortAudio belum ada, dsb.
            self.devices = []
            messagebox.showwarning("Audio", f"Tidak bisa membaca perangkat audio:\n{exc}")
        names = ["(default)"] + [n for n, _ in self.devices]
        self.dev_var = tk.StringVar(value=names[0])
        ttk.Combobox(s, textvariable=self.dev_var, values=names, width=58,
                     state="readonly").grid(row=1, column=1, columnspan=4, sticky="w", padx=6, pady=(6, 0))
        self.hide_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(s, text="Sembunyikan teks selama latihan (tampil setelah Selesai)",
                        variable=self.hide_var).grid(row=2, column=0, columnspan=5, sticky="w", pady=(8, 0))
        self.keep_var = tk.BooleanVar(value=DEFAULT_KEEP_FILLERS)
        ttk.Checkbutton(s, text="Tangkap bunyi \"eee/emm\" (eksperimental)",
                        variable=self.keep_var).grid(row=3, column=0, columnspan=5, sticky="w")

        # --- transkrip ---
        self.transcript_card = th.Card(parent, "Transkrip", fam)
        self.transcript_card.pack(fill="both", expand=True)
        tb = self.transcript_card.body
        wrap = tk.Frame(tb, bg=th.CARD)
        wrap.pack(fill="both", expand=True)
        self.txt = tk.Text(wrap, wrap="word", font=(fam, 15), bg=th.CARD, fg=th.TEXT, relief="flat", bd=0,
                           padx=4, pady=4, spacing1=2, spacing2=5, spacing3=6, highlightthickness=0,
                           cursor="arrow", insertwidth=0)
        sb = ttk.Scrollbar(wrap, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set, state="disabled")
        self.txt.tag_configure("final", foreground=th.TEXT)
        self.txt.tag_configure("partial", foreground="#8A94A3", font=(fam, 15, "italic"))
        self.txt.tag_configure("hes", background=th.HES_BG, foreground=th.HES_FG)
        self.txt.tag_configure("dis", background=th.DIS_BG, foreground=th.DIS_FG)
        self.txt.tag_configure("pause", background=th.PAUSE_BG, foreground=th.PAUSE_FG, font=(fam, 12, "italic"))
        self.txt.tag_configure("hint", foreground=th.MUTED, font=(fam, 13, "italic"))
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._set_text_hint("Tekan Mulai, lalu bicaralah. Transkrip muncul di sini; "
                            "teks abu-abu miring masih sementara.")

        legend = tk.Frame(tb, bg=th.CARD)
        legend.pack(fill="x", pady=(8, 0))
        for text, bg, fg in ((" eee / emm ", th.HES_BG, th.HES_FG), (" kata pengisi ", th.DIS_BG, th.DIS_FG),
                             (" jeda panjang ", th.PAUSE_BG, th.PAUSE_FG)):
            tk.Label(legend, text=text, bg=bg, fg=fg, font=(fam, 9)).pack(side="left", padx=(0, 8))
        tk.Label(legend, text="abu-abu miring = teks sementara", bg=th.CARD, fg=th.MUTED,
                 font=(fam, 9)).pack(side="left")

    def _build_right(self, parent, fam):
        # --- kecepatan ---
        pace = th.Card(parent, "Kecepatan bicara", fam)
        pace.pack(fill="x", pady=(0, 8))
        row = tk.Frame(pace.body, bg=th.CARD)
        row.pack(fill="x")
        self.pace_num = tk.Label(row, text="—", bg=th.CARD, fg=th.TEXT, font=(fam, 28, "bold"))
        self.pace_num.pack(side="left")
        tk.Label(row, text=" kata/menit", bg=th.CARD, fg=th.MUTED, font=(fam, 11)).pack(side="left", pady=(10, 0))
        self.pace_chip = tk.Label(row, text="", font=(fam, 10, "bold"), padx=10, pady=3)
        self.pace_chip.pack(side="right")
        self.pace_gauge = th.PaceGauge(pace.body, PACE_SLOW_WPM, PACE_FAST_WPM, fam)
        self.pace_gauge.pack(fill="x", pady=(8, 0))
        self.pace_cap = tk.Label(pace.body, text="", bg=th.CARD, fg=th.MUTED, font=(fam, 9),
                                 justify="left", anchor="w", wraplength=325)
        self.pace_cap.pack(fill="x", pady=(4, 0))
        self._set_pace(pace_from_finals([]), None)

        # --- kata pengisi ---
        fill = th.Card(parent, "Kata pengisi", fam)
        fill.pack(fill="x", pady=(0, 8))
        row = tk.Frame(fill.body, bg=th.CARD)
        row.pack(fill="x")
        self.fill_num = tk.Label(row, text="0", bg=th.CARD, fg=th.TEXT, font=(fam, 28, "bold"))
        self.fill_num.pack(side="left")
        tk.Label(row, text=" terdeteksi", bg=th.CARD, fg=th.MUTED, font=(fam, 11)).pack(side="left", pady=(10, 0))
        self.fill_detail = tk.Label(fill.body, text="", bg=th.CARD, fg=th.TEXT, font=(fam, 10),
                                    justify="left", anchor="w", wraplength=325)
        self.fill_detail.pack(fill="x")
        tk.Label(fill.body, text="Whisper sering menghapus \"eee/emm\", jadi hitungan bisa terlalu rendah.", bg=th.CARD, fg=th.MUTED, font=(fam, 9),
                 justify="left", anchor="w", wraplength=325).pack(fill="x", pady=(4, 0))

        # --- jeda ---
        pz = th.Card(parent, "Jeda", fam)
        pz.pack(fill="x")
        row = tk.Frame(pz.body, bg=th.CARD)
        row.pack(fill="x")
        self.pause_num = tk.Label(row, text="—", bg=th.CARD, fg=th.TEXT, font=(fam, 28, "bold"))
        self.pause_num.pack(side="left")
        tk.Label(row, text=" dtk diam", bg=th.CARD, fg=th.MUTED, font=(fam, 11)).pack(side="left", pady=(10, 0))
        self.pause_cap = tk.Label(pz.body, text="", bg=th.CARD, fg=th.MUTED, font=(fam, 9),
                                  justify="left", anchor="w", wraplength=325)
        self.pause_cap.pack(fill="x", pady=(4, 0))
        self._set_pause_caption(0, 0.0)

    # ---- helper tampilan -------------------------------------------------- #
    def _set_info(self, text: str) -> None:
        self.info_var.set(text)
        if text:
            self.info_label.pack(fill="x")
        else:
            self.info_label.pack_forget()

    def _set_status(self, text: str, state: str) -> None:
        self.pill.set(text, state)

    def _set_text_hint(self, msg: str) -> None:
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("end", msg, "hint")
        self.txt.configure(state="disabled")

    def _set_pace(self, pace, overall_wpm) -> None:
        text, bg, fg = PACE_CHIPS[pace.label]
        self.pace_chip.configure(text=text, bg=bg, fg=fg)
        self.pace_num.configure(text="—" if pace.wpm is None else f"{pace.wpm:.0f}",
                                fg=th.MUTED if pace.wpm is None else th.TEXT)
        self.pace_gauge.set(pace.wpm)
        lines = [f"±{PACE_WINDOW_S:.0f} dtk bicara terakhir (perkiraan)."]
        if pace.wpm is None:
            lines = [f"Angka muncul setelah ±{PACE_MIN_SPEAKING_S:.0f} dtk bicara."]
        if overall_wpm:
            lines.append(f"Seluruh sesi: {overall_wpm:.0f} kata/menit (termasuk jeda).")
        self.pace_cap.configure(text="\n".join(lines))

    def _set_pause_caption(self, n: int, total_s: float) -> None:
        self.pause_cap.configure(
            text=f"Jeda panjang (≥ {LONG_PAUSE_S:.0f} dtk): {n} kali, total {fmt_num(total_s)} dtk.")

    def _set_pause_live(self, seconds) -> None:
        if seconds is None:
            self.pause_num.configure(text="—", fg=th.MUTED)
            return
        self.pause_num.configure(text=fmt_num(seconds), fg=th.BAD if seconds >= LONG_PAUSE_S else th.TEXT)

    def _update_cards(self) -> None:
        s = self.session
        st = s.stats()
        self._words = st.words
        self._set_pace(pace_from_finals(s.finals), st.wpm_overall if st.words else None)
        self.fill_num.configure(text=str(st.filler_total))
        fmt = lambda d: ", ".join(f"{k} ×{v}" for k, v in sorted(d.items(), key=lambda x: -x[1])) or "-"
        self.fill_detail.configure(
            text=f"Hesitasi: {fmt(st.hesitations)}\nKata pengisi: {fmt(st.discourse)}")
        self._set_pause_caption(st.long_pauses, st.long_pause_total_s)

    # ---- Start / Stop ----------------------------------------------------- #
    def start(self):
        self.btn_start.config(state="disabled")
        self._set_status("Memuat model…", "loading")
        self._set_info("Memuat model… (pertama kali bisa lama / perlu unduh)")
        model = self.model_var.get()
        lang = LANGS[self.lang_var.get()]
        threading.Thread(target=self._load_model, args=(model, lang), daemon=True).start()

    def _load_model(self, model, lang):
        try:
            if self.backend_key != (model, lang):
                self.backend = FasterWhisperBackend(model, lang)
                self.backend_key = (model, lang)
            self.ui_q.put(("loaded", (model, lang)))
        except Exception as exc:
            self.ui_q.put(("error", f"Gagal memuat model:\n{exc}"))

    def _begin_stream(self, model, lang):
        try:
            import sounddevice as sd

            ts = time.strftime("%Y%m%d_%H%M%S")
            os.makedirs(SESSIONS_DIR, exist_ok=True)
            self.base_path = os.path.join(SESSIONS_DIR, f"session_{ts}")
            cfg = {"model": model, "language": lang, "device": self.dev_var.get(),
                   "vad": "webrtc/2", "partial_interval_s": 1.0, "silence_end_s": 0.7,
                   "hide_text": self.hide_var.get()}
            keep = bool(self.keep_var.get())
            cfg["keep_fillers_prompt"] = FILLER_PROMPT if keep else None
            self.backend.initial_prompt = FILLER_PROMPT if keep else None
            self.session = Session(cfg)
            self.engine = StreamingTranscriber(
                self.backend, WebRTCVAD(2), on_event=lambda ev: self.ui_q.put(("event", ev)),
                log_path=self.base_path + "_events.jsonl")

            dev = dict(self.devices).get(self.dev_var.get())  # None = default
            self.overflows = 0
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                         blocksize=SAMPLE_RATE * 30 // 1000, device=dev,
                                         callback=self._audio_cb)
            self.stream.start()
            self.running = True
            self.pause.reset()
            self._t0, self._t_end, self._words = time.monotonic(), None, 0
            self.btn_stop.config(state="normal")
            self._set_status("○ Mendengarkan", "listening")
            self._set_info("")
            self.settings_card.pack_forget()          # beri ruang lebih untuk transkrip
            self._render()
        except Exception as exc:
            if self.engine:
                self.engine.stop(flush=False)
                self.engine = None
            self.btn_start.config(state="normal")
            self._set_status("Siap", "idle")
            self._set_info("")
            messagebox.showerror("Mikrofon", f"Gagal membuka mikrofon:\n{exc}")

    def _audio_cb(self, indata, frames, time_info, status):
        # Dipanggil thread audio: harus cepat. Engine hanya VAD + enqueue.
        if status:
            self.overflows += 1
        chunk = indata[:, 0].copy()
        self.level = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) / 32768.0
        self.engine.feed(chunk)

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.btn_stop.config(state="disabled")
        self._set_status("Menyelesaikan kalimat terakhir…", "finishing")
        try:
            self.stream.stop()
            self.stream.close()
        finally:
            threading.Thread(target=self._finish, daemon=True).start()

    def _finish(self):
        self.engine.stop(flush=True)       # menunggu semua job selesai
        self.ui_q.put(("stopped", None))

    # ---- Loop UI ---------------------------------------------------------- #
    def _poll(self):
        try:
            while True:
                kind, payload = self.ui_q.get_nowait()
                if kind == "loaded":
                    self._begin_stream(*payload)
                elif kind == "error":
                    self.btn_start.config(state="normal")
                    self._set_status("Siap", "idle")
                    self._set_info("")
                    messagebox.showerror("Error", payload)
                elif kind == "event" and self.session is not None:
                    self.session.handle(payload)
                    self._render()
                elif kind == "stopped":
                    self._on_stopped()
        except queue.Empty:
            pass
        if self.running and self.engine is not None:
            speaking = self.engine.in_speech
            self._set_status("● Berbicara" if speaking else "○ Mendengarkan",
                             "speaking" if speaking else "listening")
            self.level_bar["value"] = min(100, self.level * 400)
            self._set_pause_live(self.pause.update(speaking, time.monotonic()))
        else:
            self.level_bar["value"] = 0
        if self._t0 is not None:
            elapsed = (self._t_end or time.monotonic()) - self._t0
            self.clock_var.set(f"{fmt_clock(elapsed)}  ·  {self._words} kata")
        self.root.after(100, self._poll)

    def _render(self, force_show: bool = False):
        s = self.session
        if s is None:
            return
        hide = self.hide_var.get() and not force_show
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        if hide:
            self.txt.insert("end", "(teks disembunyikan selama latihan — akan tampil setelah Selesai)", "hint")
        else:
            chunks = render_chunks(s.finals)
            for text, tag in chunks:
                self.txt.insert("end", text, tag or "final")
            if s.partial_text:
                self.txt.insert("end", (" " if chunks else "") + s.partial_text, "partial")
            if not chunks and not s.partial_text:
                self.txt.insert("end", "Mendengarkan… mulailah bicara.", "hint")
            self.txt.see("end")
        self.txt.configure(state="disabled")
        self._update_cards()

        lat = s.latency_summary()
        fmt = lambda v, u="s": "-" if v is None else f"{v:.2f} {u}"
        skipped = self.engine.stats()["busy_skips"] if self.engine else 0
        self.lat_var.set(
            f"Detail teknis — latency terakhir: {fmt(lat['last_latency_s'])}   |   rata-rata partial: "
            f"{fmt(lat['partial_latency_mean_s'])}   |   RTF rata-rata: "
            f"{'-' if lat['rtf_mean'] is None else lat['rtf_mean']}   |   partial dilewati: {skipped}"
            f"   |   audio overflow: {self.overflows}")

    def _on_stopped(self):
        files = self.session.save(self.base_path, self.engine.stats())
        self._t_end = time.monotonic()
        self._render(force_show=True)
        self._set_pause_live(None)
        self._set_status("Selesai", "done")
        self.btn_start.config(state="normal")
        self._set_info("Tersimpan: " + ", ".join(files) + f", {self.base_path}_events.jsonl")
        self.settings_card.pack(fill="x", pady=(0, 10), before=self.transcript_card)
        self.engine = None


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
