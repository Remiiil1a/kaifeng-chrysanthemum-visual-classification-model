"""Tkinter 界面控件：构建布局、配置样式，不包含推理逻辑。"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


UI = "Microsoft YaHei UI"
MONO = "Cascadia Mono"
BG = "#F3F1E9"
CARD = "#FFFFFF"
INK = "#21332B"
MUTED = "#5E6D66"
ACCENT = "#28654F"
ACCENT_DARK = "#174838"
ACCENT_SOFT = "#ECF4EE"
LINE = "#D9DFD3"
PREVIEW_BG = "#EDEBE2"
WARN = "#91452B"
ALT_ROW = "#FAFBF7"
IMAGE_PATTERNS = "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"


def card(parent: tk.Misc) -> tk.Frame:
    return tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1)


def button(parent: tk.Misc, text: str, command, font, *, primary: bool = False) -> tk.Button:
    options = dict(text=text, command=command, font=font, relief="flat", bd=0,
                   padx=17, pady=7, cursor="hand2", takefocus=True)
    if primary:
        options.update(bg=ACCENT, fg="#FFFFFF", activebackground=ACCENT_DARK,
                       activeforeground="#FFFFFF", disabledforeground="#F2F6F2",
                       highlightbackground=ACCENT, highlightcolor=ACCENT_DARK, highlightthickness=1)
    else:
        options.update(bg=CARD, fg=INK, activebackground="#EAF1EB", activeforeground=INK,
                       disabledforeground="#8B958B",
                       highlightbackground="#CDD8CF", highlightcolor="#8FA99A", highlightthickness=1)
    return tk.Button(parent, **options)


def configure_styles(root: tk.Misc) -> None:
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure("Batch.Treeview", background=CARD, fieldbackground=CARD, foreground=INK,
                    rowheight=28, font=(UI, 10), borderwidth=0, relief="flat")
    style.map("Batch.Treeview", background=[("selected", "#DCEBE2")], foreground=[("selected", INK)])
    style.configure("Batch.Treeview.Heading", background="#F3F5EF", foreground=MUTED,
                    font=(UI, 9, "bold"), relief="flat", borderwidth=0, padding=(8, 6))
    style.map("Batch.Treeview.Heading", background=[("active", "#EAF0E9")])
    style.configure("Accent.Horizontal.TProgressbar", troughcolor="#E4E8DD", background=ACCENT,
                    bordercolor="#E4E8DD", lightcolor=ACCENT, darkcolor=ACCENT, thickness=7)
