"""开封菊花识别桌面界面：Tkinter 视图与后台推理调度。"""

from __future__ import annotations

import argparse
import io
import queue
import sys
import threading
from pathlib import Path

if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

import tkinter as tk  # noqa: E402
import tkinter.font as tkfont  # noqa: E402
from tkinter import filedialog, ttk  # noqa: E402

from PIL import Image, ImageOps, ImageTk  # noqa: E402

import gui_texts as texts  # noqa: E402
from common import BEST_WEIGHTS  # noqa: E402
from gui_candidates import CandidateView  # noqa: E402
from gui_engine import (  # noqa: E402
    InputError,
    Prediction,
    Predictor,
    format_confidence,
    list_images,
    load_image,
    recognize,
)
from gui_status import build_empty, build_error, build_loading  # noqa: E402
from gui_widgets import (  # noqa: E402
    ACCENT_DARK,
    ACCENT_SOFT,
    BG,
    CARD,
    IMAGE_PATTERNS,
    INK,
    LINE,
    MONO,
    MUTED,
    PREVIEW_BG,
    UI,
    WARN,
    button,
    card,
    configure_styles,
)


class ChrysanthemumApp:
    """开封菊花识别主窗口；界面只读图片，推理在单个后台线程执行。"""

    def __init__(
        self,
        root: tk.Tk,
        *,
        weights=BEST_WEIGHTS,
        batch_size: int = 4,
        poll_ms: int = 40,
    ) -> None:
        self.root = root
        self._weights = weights
        self._batch_size = max(1, int(batch_size))
        self._poll_ms = max(1, int(poll_ms))
        self._closed = False
        self._predictions: dict[Path, Prediction] = {}
        self._paths: list[Path] = []
        self._display_names: dict[Path, str] = {}
        self._row_ids: dict[Path, str] = {}
        self._source_target: Path | None = None
        self._selected_path: Path | None = None
        self._finished = True
        self._manual_selection = False
        self._active_job: int | None = None
        self._next_job_id = 0
        self._cancel_event: threading.Event | None = None
        self._predictor: Predictor | None = None
        self._preview_image: Image.Image | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._previewed_path: Path | None = None
        self._full_source_text = texts.NO_SOURCE
        self._fatal_message: str | None = None

        self._events: queue.SimpleQueue = queue.SimpleQueue()
        self._work_queue: queue.Queue = queue.Queue()

        configure_styles(root)
        root.configure(bg=BG)
        root.title(texts.TITLE)
        self._fit_to_screen()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<F5>", self.rerun)

        self.fonts: dict[str, tuple[str | int, ...]] = {
            "title": (UI, 20, "bold"),
            "hero": (UI, 15, "bold"),
            "body": (UI, 10),
            "row": (UI, 10, "bold"),
            "small": (UI, 9),
            "mono": (MONO, 9),
            "percent": (UI, 16, "bold"),
            "button": (UI, 10, "bold"),
            "secondary": (UI, 10),
            "caption": (UI, 8),
        }
        self._source_font = tkfont.Font(root=root, family=UI, size=10)
        self._build_ui()

        self._worker = threading.Thread(
            target=self._worker_loop, name="chrysanthemum-recognizer", daemon=True
        )
        self._worker.start()
        self._poll_id = root.after(self._poll_ms, self._poll_events)

    # 只读别名，便于外部测试检查显示名、行号映射与任务编号。
    @property
    def _names(self) -> dict[Path, str]:
        return self._display_names

    @property
    def _row_by_path(self) -> dict[Path, str]:
        return self._row_ids

    @property
    def _job_id(self) -> int:
        return self._next_job_id

    @property
    def _position_by_path(self) -> dict[Path, int]:
        return {path: index for index, path in self._path_by_index.items()}

    def _fit_to_screen(self) -> None:
        screen_w = max(1, self.root.winfo_screenwidth())
        screen_h = max(1, self.root.winfo_screenheight())
        width = min(1180, max(1, screen_w - 24))
        height = min(850, max(1, screen_h - 80))
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 3)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        min_w = 1040 if width >= 1040 else width
        min_h = 810 if height >= 810 else height
        self.root.minsize(min_w, min_h)

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg=BG)
        container.pack(fill="both", expand=True, padx=26, pady=(12, 8))
        self._build_header(container)
        self._build_toolbar(container)
        self._build_main(container)
        self._build_batch_card(container)
        self._build_footer(container)

    def _build_header(self, parent: tk.Frame) -> None:
        header = tk.Frame(parent, bg=BG)
        header.pack(fill="x")
        header.grid_columnconfigure(0, weight=1)
        title_box = tk.Frame(header, bg=BG)
        title_box.grid(row=0, column=0, sticky="w")
        tk.Label(title_box, text=texts.TITLE, font=self.fonts["title"], fg=INK, bg=BG, anchor="w").pack(anchor="w")
        tk.Label(title_box, text=texts.SUBTITLE, font=self.fonts["body"], fg=MUTED, bg=BG, anchor="w").pack(anchor="w", pady=(3, 0))
        badge = tk.Label(
            header, text=texts.BADGE, font=(UI, 9, "bold"), fg=ACCENT_DARK, bg=ACCENT_SOFT,
            padx=13, pady=6,
        )
        badge.grid(row=0, column=1, sticky="e", padx=(12, 0))

    def _build_toolbar(self, parent: tk.Frame) -> None:
        bar = tk.Frame(parent, bg=BG)
        bar.pack(fill="x", pady=(8, 8))
        self.choose_image_button = button(
            bar, texts.CHOOSE_IMAGE, self.choose_image, self.fonts["button"], primary=True
        )
        self.choose_image_button.pack(side="left")
        self.choose_folder_button = button(
            bar, texts.CHOOSE_FOLDER, self.choose_folder, self.fonts["secondary"]
        )
        self.choose_folder_button.pack(side="left", padx=(8, 0))
        self.rerun_button = button(
            bar, texts.RERUN, self.rerun, self.fonts["secondary"]
        )
        self.rerun_button.pack(side="left", padx=(8, 0))
        self.rerun_button.configure(state="disabled")
        self.source_label = tk.Label(
            bar, text=texts.NO_SOURCE, font=self.fonts["body"], fg=MUTED, bg=BG, anchor="e"
        )
        self.source_label.pack(side="right", fill="x", expand=True, padx=(16, 0))
        self._source_full_text = texts.NO_SOURCE
        self.source_label.bind("<Configure>", self._on_source_label_configure)

    def _build_main(self, parent: tk.Frame) -> None:
        main = tk.Frame(parent, bg=BG)
        main.pack(fill="both", expand=True)
        main.grid_columnconfigure(0, weight=4, uniform="main")
        main.grid_columnconfigure(1, weight=6, uniform="main")
        main.grid_rowconfigure(0, weight=1)
        self._build_preview_card(main)
        self._build_result_card(main)

    def _build_preview_card(self, parent: tk.Frame) -> None:
        preview_card = card(parent)
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        preview_card.grid_columnconfigure(0, weight=1)
        preview_card.grid_rowconfigure(1, weight=1)
        head = tk.Frame(preview_card, bg=CARD)
        head.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 10))
        head.grid_columnconfigure(0, weight=1)
        title = tk.Label(head, text=texts.PREVIEW_TITLE, font=self.fonts["row"], fg=INK, bg=CARD, anchor="w")
        title.grid(row=0, column=0, sticky="w")
        self.preview_counter = tk.Label(head, text=texts.PREVIEW_EMPTY, font=self.fonts["small"], fg=MUTED, bg=CARD, anchor="e")
        self.preview_counter.grid(row=0, column=1, sticky="e")
        body = tk.Frame(preview_card, bg=PREVIEW_BG, highlightbackground=LINE, highlightthickness=1)
        body.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 10))
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self.preview = tk.Canvas(body, bg=PREVIEW_BG, highlightthickness=0, bd=0, height=300)
        self.preview.grid(row=0, column=0, sticky="nsew")
        self.preview.bind("<Configure>", self._on_preview_configure)
        self.preview_caption = tk.Label(
            preview_card, text=texts.PREVIEW_CAPTION, font=self.fonts["small"], fg=MUTED, bg=CARD, anchor="w"
        )
        self.preview_caption.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 12))

    def _build_result_card(self, parent: tk.Frame) -> None:
        result_card = card(parent)
        result_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        result_card.grid_columnconfigure(0, weight=1)
        result_card.grid_rowconfigure(1, weight=0)
        head = tk.Frame(result_card, bg=CARD)
        head.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 10))
        head.grid_columnconfigure(0, weight=1)
        tk.Label(head, text=texts.RESULT_TITLE, font=self.fonts["row"], fg=INK, bg=CARD, anchor="w").grid(row=0, column=0, sticky="w")
        tk.Label(head, text=texts.RESULT_TAG, font=self.fonts["small"], fg=MUTED, bg=CARD, anchor="e").grid(row=0, column=1, sticky="e")
        holder = tk.Frame(result_card, bg=CARD, height=335)
        holder.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))
        holder.grid_propagate(False)
        self._holder = holder
        fonts = {
            "hero": self.fonts["hero"],
            "percent": self.fonts["percent"],
            "row": (UI, 9, "bold"),
            "mono": (MONO, 8),
            "small": self.fonts["caption"],
            "body": (UI, 9),
        }
        self.candidates = CandidateView(holder, fonts)
        self.candidates.frame.pack(fill="both", expand=True)
        self._compact_candidates(self.candidates)
        holder.pack_propagate(False)
        holder.grid_propagate(False)
        holder.configure(height=335)
        self._panels: dict[str, tk.Frame] = {}
        self._build_panels(holder)

    def _compact_candidates(self, view: CandidateView) -> None:
        """收紧候选表的纵向留白，使 Top1–Top5 完整落在 335px 的 holder 内。"""
        for label in view.hero.winfo_children():
            info = label.grid_info()
            row, column = int(info["row"]), int(info["column"])
            if column == 1 and row == 0:
                label.grid_configure(pady=(6, 0))
            elif column == 1 and row == 2:
                label.grid_configure(pady=(0, 6))
            elif column == 0 and row == 0:
                label.grid_configure(pady=(6, 0))
            elif column == 0 and row == 2:
                label.grid_configure(pady=(0, 6))
        table = view.rows[0]["rank"].master
        for label in table.winfo_children():
            info = label.grid_info()
            if int(info["row"]) == 0:
                label.grid_configure(pady=4)
            else:
                label.grid_configure(pady=3)
        note = view.frame.winfo_children()[-1]
        note.grid_configure(pady=(6, 0))

    def _build_panels(self, holder: tk.Frame) -> None:
        self._panels["result"] = self.candidates.frame
        for name in ("empty", "loading", "error"):
            panel = tk.Frame(holder, bg=CARD)
            panel.place(relx=0, rely=0, relwidth=1, relheight=1)
            self._panels[name] = panel
        build_empty(self._panels["empty"], self.fonts)
        self.loading_message = build_loading(self._panels["loading"], self.fonts)
        self.error_title, self.error_message = build_error(self._panels["error"], self.fonts)
        self._panels["empty"].tkraise()

    def _build_batch_card(self, parent: tk.Frame) -> None:
        batch_card = card(parent)
        batch_card.pack(fill="both", expand=False, pady=(14, 0))
        batch_card.grid_columnconfigure(0, weight=1)
        head = tk.Frame(batch_card, bg=CARD)
        head.grid(row=0, column=0, sticky="ew", padx=16, pady=(10, 6))
        head.grid_columnconfigure(0, weight=1)
        tk.Label(head, text=texts.BATCH_TITLE, font=self.fonts["row"], fg=INK, bg=CARD, anchor="w").grid(row=0, column=0, sticky="w")
        self.summary = tk.Label(head, text=texts.BATCH_EMPTY, font=self.fonts["small"], fg=MUTED, bg=CARD, anchor="e")
        self.summary.grid(row=0, column=1, sticky="e")

        tk.Label(head, text=texts.BATCH_HINT, font=self.fonts["small"], fg=MUTED, bg=CARD, anchor="e").grid(row=1, column=0, columnspan=2, sticky="e")
        table_wrap = tk.Frame(batch_card, bg=CARD)
        table_wrap.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 10))
        table_wrap.grid_columnconfigure(0, weight=1)
        table_wrap.grid_rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            table_wrap, columns=("index", "file", "top1", "score"),
            show="headings", height=4, style="Batch.Treeview", selectmode="browse",
        )
        for column, heading in zip(self.tree["columns"], texts.COLUMNS):
            self.tree.heading(column, text=heading, anchor="w" if column != "score" else "e")
            self.tree.column(column, width=54, minwidth=48, anchor="center", stretch=False)
        self.tree.column("file", width=380, minwidth=180, anchor="w", stretch=True)
        self.tree.column("top1", width=170, minwidth=130, anchor="w", stretch=False)
        self.tree.column("score", width=120, minwidth=100, anchor="e", stretch=False)
        scroll = ttk.Scrollbar(table_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.tag_configure("pending", foreground=MUTED)
        self.tree.tag_configure("success", foreground=INK)
        self.tree.tag_configure("error", foreground=WARN)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

    def _build_footer(self, parent: tk.Frame) -> None:
        footer = tk.Frame(parent, bg=BG)
        footer.pack(fill="x", pady=(10, 0))
        footer.grid_columnconfigure(0, weight=1)
        self.status = tk.Label(footer, text=texts.FOOTER_READY, font=self.fonts["small"], fg=MUTED, bg=BG, anchor="w")
        self.status.grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(
            footer, style="Accent.Horizontal.TProgressbar", orient="horizontal",
            mode="determinate", maximum=100.0, value=0.0, length=190,
        )
        self.progress.grid(row=0, column=1, sticky="e", padx=(16, 8))
        self._progress_percent = tk.Label(footer, text="0%", font=self.fonts["small"], fg=MUTED, bg=BG, width=5, anchor="e")
        self._progress_percent.grid(row=0, column=2, sticky="e")

    def _set_source_text(self, text: str, *, error: bool = False) -> None:
        self._source_full_text = text
        self.source_label.configure(fg=WARN if error else INK)
        self._elide_source()

    def _on_source_label_configure(self, _event) -> None:
        self._elide_source()

    def _elide_source(self) -> None:
        full = self._source_full_text
        width = self.source_label.winfo_width()
        if width <= 1:
            width = max(120, self.root.winfo_width() - 620)
        limit = max(40, width - 6)
        if self._source_font.measure(full) <= limit:
            text = full
        else:
            lo, hi = 0, len(full)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._source_font.measure(full[:mid] + "…") <= limit:
                    lo = mid
                else:
                    hi = mid - 1
            text = (full[:lo].rstrip() + "…") if lo > 0 else "…"
        try:
            if self.source_label.cget("text") != text:
                self.source_label.configure(text=text)
        except tk.TclError:
            pass

    def _on_preview_configure(self, _event=None) -> None:
        self._draw_preview()

    def _draw_preview(self) -> None:
        if self._closed:
            return
        canvas = self.preview
        try:
            width = canvas.winfo_width()
            height = canvas.winfo_height()
        except tk.TclError:
            return
        canvas.delete("preview")
        if self._preview_image is None:
            if width > 1 and height > 1:
                canvas.create_text(
                    width // 2, height // 2, text=texts.PREVIEW_CAPTION,
                    font=self.fonts["small"], fill=MUTED, anchor="center", tags="preview",
                )
            return
        if width <= 2 or height <= 2:
            return
        box = (max(1, width - 24), max(1, height - 24))
        try:
            fitted = ImageOps.contain(self._preview_image, box, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(fitted)
        except (tk.TclError, OSError, ValueError):
            return
        self._preview_photo = photo
        canvas.create_image(width // 2, height // 2, image=photo, anchor="center", tags="preview")

    def _show_panel(self, name: str) -> None:
        panel = self._panels.get(name)
        if panel is not None:
            panel.tkraise()

    def _worker_loop(self) -> None:
        """后台线程：延迟加载真实权重，逐张识别；不调用任何 Tk 接口。"""
        while True:
            item = self._work_queue.get()
            if item is None:
                return
            job_id, paths, cancel_event = item
            if cancel_event.is_set():
                continue
            try:
                if self._predictor is None:
                    self._predictor = Predictor(self._weights)
                if cancel_event.is_set():
                    continue
                self._events.put(("ready", job_id))
                recognize(
                    paths,
                    predictor=self._predictor,
                    batch_size=self._batch_size,
                    on_result=lambda outcome, job_id=job_id: self._events.put(("result", job_id, outcome)),
                    is_cancelled=cancel_event.is_set,
                )
            except Exception as exc:
                if not cancel_event.is_set():
                    self._events.put(("fatal", job_id, str(exc).strip() or type(exc).__name__))
                continue
            if not cancel_event.is_set():
                self._events.put(("done", job_id))

    def _poll_events(self) -> None:
        if self._closed:
            return
        try:
            while not self._closed:
                try:
                    event = self._events.get_nowait()
                except queue.Empty:
                    break
                self._handle_event(event)
        except tk.TclError:
            pass
        finally:
            if not self._closed:
                try:
                    self._poll_id = self.root.after(self._poll_ms, self._poll_events)
                except tk.TclError:
                    pass

    def _handle_event(self, event: tuple) -> None:
        if self._closed or len(event) < 2 or event[1] != self._active_job:
            return
        kind = event[0]
        if kind == "ready":
            self._on_ready()
        elif kind == "result":
            self._on_result(event[2])
        elif kind == "done":
            self._on_done()
        elif kind == "fatal":
            self._on_fatal(event[2])

    def _cancel_active(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._cancel_event = None
        self._next_job_id += 1
        self._active_job = None

    def _clear_batch(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self._predictions = {}
        self._paths = []
        self._display_names = {}
        self._row_ids = {}
        self._path_by_index = {}
        self._selected_path = None
        self._source_target = None
        self._finished = True
        self._manual_selection = False
        self._fatal_message = None
        self._preview_image = None
        self._preview_photo = None
        self._previewed_path = None
        self.preview_counter.configure(text=texts.PREVIEW_EMPTY)
        self.preview_caption.configure(text=texts.PREVIEW_CAPTION)
        self.progress.configure(value=0.0)
        self._progress_percent.configure(text="0%")
        self._draw_preview()

    def _fail_source(self, text: str) -> None:
        self.error_title.configure(text=texts.BAD_SOURCE_TITLE)
        self.error_message.configure(text=text)
        self._panels["error"].tkraise()
        self.source_label.configure(fg=WARN)
        self.status.configure(text=text, fg=WARN)
        self.summary.configure(text=texts.BATCH_EMPTY)
        self.rerun_button.configure(state="disabled")

    def open_source(self, source: str | Path) -> None:
        """读取新的图片或文件夹；取消旧任务后立即显示新批次的待识别行。"""
        if self._closed:
            return
        raw = Path(source).expanduser()
        self._cancel_active()
        self._clear_batch()
        try:
            paths = list_images(raw)
        except (InputError, OSError) as exc:
            self._set_source_text(str(raw), error=True)
            self._fail_source(str(exc))
            return
        self._next_job_id += 1
        job_id = self._next_job_id
        self._active_job = job_id
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        target = raw.resolve()
        self._source_target = target
        base = target if target.is_dir() else target.parent
        self._paths = list(paths)
        self._predictions = {}
        self._path_by_index = {}
        self._finished = False
        self._manual_selection = False
        for index, path in enumerate(self._paths, start=1):
            try:
                name = path.relative_to(base).as_posix()
            except ValueError:
                name = path.name
            self._display_names[path] = name
            row_id = str(index)
            self._row_ids[path] = row_id
            self._path_by_index[index] = path
            values = (index, name, texts.PENDING_WORD, "—")
            self.tree.insert("", "end", iid=row_id, values=values, tags=("pending",))
        self.rerun_button.configure(state="normal")
        self._set_source_text(str(target))
        self.summary.configure(text=texts.summary_text(len(self._paths), 0, 0, done=False))
        self.loading_message.configure(text=texts.LOADING_MODEL)
        self._panels["loading"].tkraise()
        self.status.configure(text=texts.progress_text(0, len(self._paths)), fg=ACCENT_DARK)
        self._show_preview(self._paths[0], 1)
        self._work_queue.put((job_id, list(self._paths), cancel_event))

    def _show_preview(self, path: Path | None, position: int | None) -> None:
        total = len(self._paths)
        self._preview_image = None
        self._preview_photo = None
        self._previewed_path = path
        self.preview_counter.configure(text=texts.preview_position(position, total))
        if path is None:
            self.preview_caption.configure(text=texts.PREVIEW_CAPTION)
            self._draw_preview()
            return
        name = self._display_names.get(path, path.name)
        try:
            message = load_image(path)
        except Exception:
            self.preview_caption.configure(text=name + " · " + texts.READ_ERROR)
        else:
            self._preview_image = message
            self.preview_caption.configure(text=name)
        self._draw_preview()

    def _initial_dialog_dir(self) -> str:
        if self._source_target is not None:
            base = self._source_target if self._source_target.is_dir() else self._source_target.parent
            if base.is_dir():
                return str(base)
        return str(Path.cwd())

    def choose_image(self) -> None:
        try:
            chosen = filedialog.askopenfilename(
                title=texts.CHOOSE_IMAGE, initialdir=self._initial_dialog_dir(),
                filetypes=[("图片文件", IMAGE_PATTERNS), ("所有文件", "*.*")],
            )
        except (tk.TclError, OSError):
            return
        if chosen:
            self.open_source(chosen)

    def choose_folder(self) -> None:
        try:
            chosen = filedialog.askdirectory(
                title=texts.CHOOSE_FOLDER, initialdir=self._initial_dialog_dir(), mustexist=True
            )
        except (tk.TclError, OSError):
            return
        if chosen:
            self.open_source(chosen)

    def rerun(self, _event=None) -> None:
        if self._closed:
            return
        source = self._source_target
        if source is None or str(self.rerun_button.cget("state")) == "disabled":
            return
        self.open_source(source)

    def _on_ready(self) -> None:
        if self._closed:
            return
        self.loading_message.configure(text=texts.LOADING_ANALYZE)
        for path, row_id in self._row_ids.items():
            if path in self._predictions:
                continue
            self._set_row(row_id, top1=texts.RUNNING, score="—", tag="pending")

    def _set_row(self, row_id: str, *, top1=None, score=None, tag=None) -> None:
        current = self.tree.item(row_id, "values")
        if not current:
            return
        values = list(current)
        if top1 is not None:
            values[2] = top1
        if score is not None:
            values[3] = score
        options = {"values": values}
        if tag is not None:
            options["tags"] = (tag,)
        self.tree.item(row_id, **options)

    def _on_result(self, outcome: Prediction) -> None:
        if self._closed:
            return
        path = outcome.path
        row_id = self._row_ids.get(path)
        if row_id is None:
            return
        self._predictions[path] = outcome
        top1 = outcome.top1
        if outcome.ok and top1 is not None:
            self._set_row(row_id, top1=top1.label, score=format_confidence(top1.confidence), tag="success")
        else:
            self._set_row(row_id, top1=texts.missing_image(outcome), score="—", tag="error")
        self._update_progress()
        selected = self._selected_path
        if not self._manual_selection and selected is None and outcome.ok:
            self._selected_path = path
            self.tree.selection_set(row_id)
            self.tree.see(row_id)
            self.refresh_detail()
        elif selected == path:
            self.refresh_detail()

    def _counts(self) -> tuple[int, int]:
        success = sum(1 for outcome in self._predictions.values() if outcome.ok)
        return success, len(self._predictions) - success

    def _update_progress(self) -> None:
        total = len(self._paths)
        success, failed = self._counts()
        done = success + failed
        if total <= 0:
            self.progress.configure(value=0.0)
            self._progress_percent.configure(text="0%")
            return
        percent = min(100.0, done * 100.0 / total)
        self.progress.configure(value=percent)
        self._progress_percent.configure(text=f"{int(percent)}%")
        self.summary.configure(text=texts.summary_text(total, success, failed, done=False))
        self.status.configure(text=texts.progress_text(done, total), fg=ACCENT_DARK)

    def _on_done(self) -> None:
        if self._closed:
            return
        self._finished = True
        self._active_job = None
        total = len(self._paths)
        success, failed = self._counts()
        self.progress.configure(value=100.0)
        self._progress_percent.configure(text="100%")
        self.summary.configure(text=texts.summary_text(total, success, failed, done=True))
        status_text, level = texts.done_text(success, failed)
        self.status.configure(text=status_text, fg=WARN if level == "error" else ACCENT_DARK)
        if self._selected_path is None:
            if success == 0 and failed > 0:
                for path in self._paths:
                    outcome = self._predictions.get(path)
                    if outcome is not None and not outcome.ok:
                        self._selected_path = path
                        if path in self._row_ids:
                            self.tree.selection_set(self._row_ids[path])
                        break
                if self._selected_path is not None:
                    self.refresh_detail()
                else:
                    self.error_title.configure(text=texts.NO_SUCCESS_TITLE)
                    self.error_message.configure(text=texts.MODEL_ERROR_DEFAULT)
                    self.source_label.configure(fg=INK)
                    self._panels["error"].tkraise()
            elif self._manual_selection and self._selected_path is None:
                self.refresh_detail()
            else:
                self._manual_selection = False
                self.refresh_detail()
            self._finished = True
            return
        self.refresh_detail()
        self._finished = True

    def _on_fatal(self, description: str) -> None:
        if self._closed:
            return
        self._finished = True
        self._active_job = None
        message = description or texts.MODEL_ERROR_DEFAULT
        self._fatal_message = message
        self.error_title.configure(text=texts.MODEL_LOAD_ERROR_TITLE)
        self.error_message.configure(text=message)
        self._panels["error"].tkraise()
        self.status.configure(text=message, fg=WARN)
        self.loading_message.configure(text=texts.LOADING_MODEL)
        total = len(self._paths)
        returned = len(self._predictions)
        if total > 0:
            percent = min(100.0, returned * 100.0 / total)
            self.progress.configure(value=percent)
            self._progress_percent.configure(text=f"{int(percent)}%")
        self.summary.configure(text=texts.interrupted_text(total, returned))
        for path, row_id in self._row_ids.items():
            if path not in self._predictions:
                self._set_row(row_id, top1=texts.PENDING_WORD, score="—", tag="pending")
        if self._source_target is not None:
            self.rerun_button.configure(state="normal")
        self._set_source_text(str(self._source_target) if self._source_target is not None else texts.NO_SOURCE, error=True)

    def _on_tree_select(self, _event=None) -> None:
        if self._closed:
            return
        selection = self.tree.selection()
        if not selection:
            return
        row_id = selection[0]
        try:
            index = int(row_id)
        except (TypeError, ValueError):
            return
        path = self._path_by_index.get(index)
        if path is None or path == self._selected_path:
            return
        self._manual_selection = True
        self._selected_path = path
        self._show_preview(path, index)
        self.refresh_detail()

    def refresh_detail(self) -> None:
        """按当前选中行刷新右侧结果区；预览失败只在当前图片上标错。"""
        if self._closed:
            return
        path = self._selected_path
        position = self._index_of_path(path)
        if path is None:
            self._panels["empty"].tkraise()
            return
        if path not in self._predictions:
            if self._finished and self._active_job is None and self._fatal_message:
                self.error_title.configure(text=texts.MODEL_LOAD_ERROR_TITLE)
                self.error_message.configure(text=self._fatal_message)
                self._panels["error"].tkraise()
                return
            self.loading_message.configure(text=texts.LOADING_IMAGE)
            self._panels["loading"].tkraise()
            return
        outcome = self._predictions[path]
        if outcome.ok:
            self.candidates.fill(outcome)
            if position is not None and self._previewed_path != path:
                self._show_preview(path, position)
            self._panels["result"].tkraise()
            return
        self.error_title.configure(text=texts.BAD_IMAGE_TITLE)
        name = self._display_names.get(path, path.name)
        self.error_message.configure(text=f"{name}：{outcome.error or texts.MODEL_ERROR_DEFAULT}")
        self._panels["error"].tkraise()

    def _index_of_path(self, path: Path) -> int | None:
        for index, item in self._path_by_index.items():
            if item == path:
                return index
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cancel_event is not None:
            self._cancel_event.set()
        try:
            self.root.after_cancel(self._poll_id)
        except (tk.TclError, AttributeError, ValueError):
            pass
        try:
            self._work_queue.put_nowait(None)
        except Exception:
            pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="开封菊花识别桌面界面")
    parser.add_argument("path", nargs="?", help="可选的图片文件或文件夹路径；启动后自动识别")
    args = parser.parse_args(argv)
    root = tk.Tk()
    app = ChrysanthemumApp(root)
    if args.path:
        root.after(120, lambda: app.open_source(args.path))
    root.mainloop()


if __name__ == "__main__":
    main()
