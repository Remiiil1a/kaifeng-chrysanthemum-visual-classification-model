"""Top1–Top5 结果表与首选候选摘要。"""

from __future__ import annotations

import tkinter as tk

from gui_engine import Prediction, format_confidence
from gui_widgets import ACCENT_DARK, ACCENT_SOFT, ALT_ROW, CARD, INK, MUTED, UI


class CandidateView:
    def __init__(self, parent: tk.Misc, fonts: dict[str, tuple[str | int, ...]]) -> None:
        self.fonts = fonts
        self.frame = tk.Frame(parent, bg=CARD)
        self.frame.grid_columnconfigure(0, weight=1)
        self.frame.grid_rowconfigure(2, weight=1)
        self._build_hero()
        self._build_heading()
        self._build_rows()

    def _build_hero(self) -> None:
        hero = tk.Frame(self.frame, bg=ACCENT_SOFT)
        self.hero = hero
        hero.grid(row=0, column=0, sticky="ew")
        hero.grid_columnconfigure(0, weight=1)
        tk.Label(hero, text="首选候选  ·  Top1", font=(UI, 9, "bold"), fg=ACCENT_DARK, bg=ACCENT_SOFT).grid(row=0, column=0, sticky="w", padx=(14, 4), pady=(12, 0))
        self.group = tk.Label(hero, text="", font=self.fonts["hero"], fg=INK, bg=ACCENT_SOFT, anchor="w")
        self.group.grid(row=1, column=0, sticky="w", padx=(14, 4), pady=(1, 0))
        self.key = tk.Label(hero, text="", font=self.fonts["mono"], fg=ACCENT_DARK, bg=ACCENT_SOFT, anchor="w")
        self.key.grid(row=2, column=0, sticky="w", padx=(14, 4), pady=(0, 12))
        self.score = tk.Label(hero, text="", font=self.fonts["percent"], fg=ACCENT_DARK, bg=ACCENT_SOFT)
        self.score.grid(row=0, column=1, rowspan=2, sticky="e", padx=(6, 14), pady=(13, 0))
        tk.Label(hero, text="模型置信度", font=(UI, 9), fg=MUTED, bg=ACCENT_SOFT).grid(row=2, column=1, sticky="e", padx=(6, 14), pady=(0, 12))

    def _build_heading(self) -> None:
        tk.Label(self.frame, text="Top1–Top5 候选", font=(UI, 10, "bold"), fg=INK, bg=CARD, anchor="w").grid(row=1, column=0, sticky="w", padx=(12, 0), pady=(11, 4))
        tk.Label(self.frame, text="分数越高，越倾向该分组", font=self.fonts["small"], fg=MUTED, bg=CARD, anchor="e").grid(row=1, column=0, sticky="e", padx=(0, 4), pady=(11, 4))

    def _build_rows(self) -> None:
        table = tk.Frame(self.frame, bg=CARD)
        table.grid(row=2, column=0, sticky="new")
        for col, width, weight in ((0, 78, 0), (1, 108, 2), (2, 176, 3), (3, 100, 0)):
            table.grid_columnconfigure(col, minsize=width, weight=weight)
        for col, text in enumerate(("排名", "中文分组名", "对应键名", "模型置信度")):
            tk.Label(table, text=text, font=(UI, 9, "bold"), fg=MUTED, bg="#F4F6EF", anchor="e" if col == 3 else "w").grid(row=0, column=col, sticky="ew", padx=(10, 8), pady=5)
        self.rows: list[dict[str, tk.Label]] = []
        for rank in range(1, 6):
            bg = ACCENT_SOFT if rank == 1 else (ALT_ROW if rank % 2 == 0 else CARD)
            row: dict[str, tk.Label] = {}
            for col, value in enumerate((f"Top{rank}", "", "", "")):
                label = tk.Label(table, text=value, font=(self.fonts["mono"] if col == 2 else self.fonts["row"]), fg=INK, bg=bg, anchor="e" if col == 3 else "w")
                label.grid(row=rank, column=col, sticky="ew", padx=(10, 8), pady=6)
                row[("rank", "group", "key", "score")[col]] = label
            self.rows.append(row)
        tk.Label(self.frame, text="置信度是模型打分，不是准确率；低分结果建议人工复核。", font=self.fonts["small"], fg=MUTED, bg=CARD, anchor="w").grid(row=3, column=0, sticky="w", padx=(12, 0), pady=(8, 0))

    def fill(self, prediction: Prediction) -> None:
        top = prediction.candidates[0]
        self.group.configure(text=top.label)
        self.key.configure(text=top.class_key)
        self.score.configure(text=format_confidence(top.confidence))
        for rank, row in enumerate(self.rows, start=1):
            if rank <= len(prediction.candidates):
                candidate = prediction.candidates[rank - 1]
                row["rank"].configure(text=f"Top{candidate.rank}")
                row["group"].configure(text=candidate.label)
                row["key"].configure(text=candidate.class_key)
                row["score"].configure(text=format_confidence(candidate.confidence))
            else:
                row["rank"].configure(text=f"Top{rank}")
                row["group"].configure(text="—")
                row["key"].configure(text="模型未返回此名次")
                row["score"].configure(text="—")
