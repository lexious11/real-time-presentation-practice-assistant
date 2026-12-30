"""Logika sesi(tanpa GUI): menggabungkan event engine jadi teks, mengumpulkan metrik
latency, dan menyimpan hasil sesi. Dipisah dari Tkinter supaya bisa diuji otomatis."""
from __future__ import annotations

import dataclasses
import json
import os
import statistics
import time
from typing import Optional

from analysis import analyze


class Session:
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.started_at = time.time()
        self.finals: list = []
        self.partial_text = ""
        self.partial_latencies: list[float] = []
        self.rtfs: list[float] = []
        self.final_delays: list[float] = []
        self.last_latency: Optional[float] = None
        self.errors: list[str] = []
        self._last_final_seg = 0

    #input event
    def handle(self, ev) -> None:
        if ev.error:
            self.errors.append(ev.error)
        if ev.rtf > 0:
            self.rtfs.append(ev.rtf)
        if ev.kind == "partial":
            if ev.segment_id <= self._last_final_seg:   #partial usang, abaikan
                return
            self.partial_text = ev.text
            self.partial_latencies.append(ev.latency_s)
            self.last_latency = ev.latency_s
        else:
            self._last_final_seg = max(self._last_final_seg, ev.segment_id)
            self.partial_text = ""
            self.last_latency = ev.latency_s
            if ev.speech_end_to_final_s is not None:
                self.final_delays.append(ev.speech_end_to_final_s)
            if ev.text.strip():
                self.finals.append(ev)

    #output
    @property
    def committed_text(self) -> str:
        return " ".join(e.text.strip() for e in self.finals)

    def display_text(self) -> tuple[str, str]:
        """(teks final, teks partial)"""
        return self.committed_text, self.partial_text

    def latency_summary(self) -> dict:
        def m(x):
            return round(statistics.mean(x), 3) if x else None

        return {
            "last_latency_s": round(self.last_latency, 3) if self.last_latency is not None else None,
            "partial_latency_mean_s": m(self.partial_latencies),
            "partial_latency_max_s": round(max(self.partial_latencies), 3) if self.partial_latencies else None,
            "speech_end_to_final_mean_s": m(self.final_delays),
            "rtf_mean": m(self.rtfs),
            "rtf_max": round(max(self.rtfs), 3) if self.rtfs else None,
        }

    def stats(self):
        return analyze(self.finals)

    def save(self, base_path: str, engine_stats: Optional[dict] = None) -> list[str]:
        """Simpan transkrip (.txt) dan ringkasan (.json). Kembalikan daftar file."""
        os.makedirs(os.path.dirname(base_path) or ".", exist_ok=True)
        txt_path, json_path = base_path + ".txt", base_path + "_summary.json"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(self.committed_text + "\n")
        summary = {
            "config": self.config,
            "duration_s": round(time.time() - self.started_at, 1),
            "latency": self.latency_summary(),
            "engine": engine_stats or {},
            "speech_stats": dataclasses.asdict(self.stats()),
            "errors": self.errors,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return [txt_path, json_path]
