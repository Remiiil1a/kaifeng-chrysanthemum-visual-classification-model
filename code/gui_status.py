"""结果区空状态、加载状态和错误状态。"""

from __future__ import annotations

import tkinter as tk

from gui_widgets import ACCENT_DARK, CARD, INK, MUTED, UI, WARN


def build_empty(parent: tk.Frame, fonts: dict[str, tuple[str | int, ...]]) -> None:
    box = tk.Frame(parent, bg=CARD)
    box.place(relx=0.5, rely=0.45, anchor="center")
    tk.Label(box, text="选择图片，开始识别", font=fonts["hero"], fg=INK, bg=CARD).pack()
    tk.Label(box, text="单张图片或整个文件夹均可，结果会显示在这里。", font=fonts["body"], fg=MUTED, bg=CARD).pack(pady=(10, 4))
    tk.Label(box, text="每张图显示 Top1–Top5 的中文分组名、对应键名和置信度。", font=fonts["body"], fg=MUTED, bg=CARD).pack(pady=(0, 4))
    tk.Label(box, text="文件夹会递归读取；非图片文件自动忽略。", font=fonts["small"], fg=MUTED, bg=CARD).pack()


def build_loading(parent: tk.Frame, fonts: dict[str, tuple[str | int, ...]]) -> tk.Label:
    box = tk.Frame(parent, bg=CARD)
    box.place(relx=0.5, rely=0.45, anchor="center")
    tk.Label(box, text="正在识别…", font=fonts["hero"], fg=ACCENT_DARK, bg=CARD).pack()
    message = tk.Label(
        box, text="正在加载本地模型并读取图片，请稍候。", font=fonts["body"],
        fg=MUTED, bg=CARD, justify="center", wraplength=480,
    )
    message.pack(pady=(10, 0))
    tk.Label(
        box, text="完成后将逐张显示候选；可随时选择新的来源。",
        font=fonts["small"], fg=MUTED, bg=CARD, justify="center",
    ).pack(pady=(4, 0))
    return message


def build_error(parent: tk.Frame, fonts: dict[str, tuple[str | int, ...]]) -> tuple[tk.Label, tk.Label]:
    box = tk.Frame(parent, bg=CARD)
    box.place(relx=0.5, rely=0.45, anchor="center")
    title = tk.Label(box, text="", font=fonts["hero"], fg=WARN, bg=CARD)
    title.pack()
    message = tk.Label(
        box, text="", font=fonts["body"], fg=INK, bg=CARD,
        justify="center", wraplength=510,
    )
    message.pack(pady=(10, 0))
    tk.Label(
        box, text="可重新选择图片或文件夹；已返回的其他结果仍可在下方查看。",
        font=fonts["small"], fg=MUTED, bg=CARD, justify="center", wraplength=500,
    ).pack(pady=(4, 0))
    return title, message
