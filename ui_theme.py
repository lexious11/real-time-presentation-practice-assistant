"Tema terang + widget kecil untuk GUI(hanya Tkinter/ttk standar tanpa dependensi baru)."
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

#Palet (tema terang)
BG = "#F4F6F9"          #latar jendela
CARD = "#FFFFFF"        #latar kartu
BORDER = "#E2E6EC"
TEXT = "#1F2933"
MUTED = "#6B7684"
ACCENT = "#2F6FED"
ACCENT_DARK = "#2459C4"
DANGER = "#D64545"
DANGER_DARK = "#B83232"

GOOD = "#2E9E6B"        #hijau  : kecepatan pas
WARN = "#E0A020"        #kuning : terlalu lambat
BAD = "#E0564C"         #merah  : terlalu cepat / jeda panjang
ZONE_SLOW = "#F7D58B"
ZONE_OK = "#8ED1AE"
ZONE_FAST = "#F2A39B"

HES_BG, HES_FG = "#FFE0B8", "#8A3B00"     #hesitasi (eee/emm)
DIS_BG, DIS_FG = "#D9E6FF", "#1B4DB8"     #kata pengisi wacana
PAUSE_BG, PAUSE_FG = "#FFF1C9", "#8A5A00"

PILL_COLORS = {          #status -> (latar, teks)
    "idle": ("#E8ECF1", "#4B5563"),
    "loading": ("#FFF1C9", "#8A5A00"),
    "listening": ("#DCE8FF", "#1B4DB8"),
    "speaking": ("#D5F2E3", "#1B7A4E"),
    "finishing": ("#FFF1C9", "#8A5A00"),
    "done": ("#E8ECF1", "#4B5563"),
}


def pick_font_family(root: tk.Misc) -> str:
    available = set(tkfont.families(root))
    for name in ("Segoe UI", "Inter", "Helvetica Neue", "Noto Sans", "DejaVu Sans"):
        if name in available:
            return name
    return tkfont.nametofont("TkDefaultFont").actual("family")


def apply_style(root: tk.Misc, family: str) -> ttk.Style:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    root.configure(bg=BG)
    base = (family, 10)
    style.configure(".", background=BG, foreground=TEXT, font=base)
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD)
    style.configure("TLabel", background=BG, foreground=TEXT, font=base)
    style.configure("Card.TLabel", background=CARD, foreground=TEXT, font=base)
    style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=(family, 9))
    style.configure("CardMuted.TLabel", background=CARD, foreground=MUTED, font=(family, 9))
    style.configure("TCheckbutton", background=CARD, foreground=TEXT, font=base)
    style.map("TCheckbutton", background=[("active", CARD)])
    style.configure("TCombobox", fieldbackground="#FFFFFF", background="#FFFFFF",
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, arrowcolor=MUTED)
    style.map("TCombobox", fieldbackground=[("readonly", "#FFFFFF")],
              selectbackground=[("readonly", "#FFFFFF")], selectforeground=[("readonly", TEXT)])

    for name, bg, hover in (("Primary", ACCENT, ACCENT_DARK), ("Danger", DANGER, DANGER_DARK)):
        style.configure(f"{name}.TButton", background=bg, foreground="#FFFFFF", font=(family, 11, "bold"),
                        padding=(22, 9), borderwidth=0, focusthickness=0, focuscolor=bg)
        style.map(f"{name}.TButton",
                  background=[("disabled", "#C9D0DA"), ("active", hover)],
                  foreground=[("disabled", "#FFFFFF")])
    style.configure("Ghost.TButton", background=CARD, foreground=ACCENT, font=(family, 10),
                    padding=(10, 5), bordercolor=BORDER, lightcolor=CARD, darkcolor=CARD)
    style.map("Ghost.TButton", background=[("active", "#EEF3FF")])

    style.configure("Level.Horizontal.TProgressbar", troughcolor="#E5E9EF", background=ACCENT,
                    bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT, thickness=10)
    style.configure("Vertical.TScrollbar", background="#D5DAE2", troughcolor=CARD, bordercolor=CARD,
                    arrowcolor=MUTED, lightcolor="#D5DAE2", darkcolor="#D5DAE2")
    return style


class Card(tk.Frame):
    """Kartu putih dengan garis tepi tipis dan judul kecil. Isi diletakkan di `.body`."""

    def __init__(self, master, title: str, family: str, **kw):
        super().__init__(master, bg=CARD, highlightbackground=BORDER, highlightthickness=1, bd=0, **kw)
        tk.Label(self, text=title.upper(), bg=CARD, fg=MUTED, font=(family, 8, "bold"),
                 anchor="w").pack(fill="x", padx=14, pady=(8, 0))
        self.body = tk.Frame(self, bg=CARD)
        self.body.pack(fill="both", expand=True, padx=14, pady=(0, 8))


class Pill(tk.Label):
    """Label berbentuk 'pil' untuk status."""

    def __init__(self, master, family: str, **kw):
        super().__init__(master, text="Siap", font=(family, 10, "bold"), padx=14, pady=5, **kw)
        self.set("Siap", "idle")

    def set(self, text: str, state: str) -> None:
        bg, fg = PILL_COLORS[state]
        self.configure(text=text, bg=bg, fg=fg)


class PaceGauge(tk.Canvas):
    """Bar tiga zona (lambat / pas / cepat) dengan penanda posisi kecepatan saat ini."""

    def __init__(self, master, slow: float, fast: float, family: str,
                 vmin: float = 60.0, vmax: float = 220.0, **kw):
        super().__init__(master, height=48, bg=CARD, highlightthickness=0, bd=0, **kw)
        self.slow, self.fast, self.vmin, self.vmax = slow, fast, vmin, vmax
        self.family = family
        self.value: float | None = None
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, value: float | None) -> None:
        self.value = value
        self._draw()

    def _x(self, v: float, w: int) -> float:
        v = max(self.vmin, min(self.vmax, v))
        return (v - self.vmin) / (self.vmax - self.vmin) * w

    def _draw(self) -> None:
        self.delete("all")
        w = max(self.winfo_width(), 50)
        top, bot = 16, 30
        xs, xf = self._x(self.slow, w - 2), self._x(self.fast, w - 2)
        self.create_rectangle(1, top, xs, bot, fill=ZONE_SLOW, outline="")
        self.create_rectangle(xs, top, xf, bot, fill=ZONE_OK, outline="")
        self.create_rectangle(xf, top, w - 1, bot, fill=ZONE_FAST, outline="")
        small = (self.family, 8)
        self.create_text(xs, 39, text=f"{self.slow:.0f}", fill=MUTED, font=small)
        self.create_text(xf, 39, text=f"{self.fast:.0f}", fill=MUTED, font=small)
        self.create_text(4, 39, text="lambat", fill=MUTED, font=small, anchor="w")
        self.create_text(w - 4, 39, text="cepat", fill=MUTED, font=small, anchor="e")
        if self.value is not None:
            x = self._x(self.value, w - 2)
            self.create_polygon(x - 6, 2, x + 6, 2, x, 14, fill=TEXT, outline="")
            self.create_line(x, 14, x, bot + 2, fill=TEXT, width=2)
