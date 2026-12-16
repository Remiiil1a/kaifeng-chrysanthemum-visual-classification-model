"""Tk window smoke and workflow checks with the real YOLO weights."""

from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from common import ROOT as PROJECT_ROOT  # noqa: E402
from gui_engine import format_confidence  # noqa: E402

class WindowCase(unittest.TestCase):
    app = None
    root = None

    @classmethod
    def setUpClass(cls) -> None:
        import tkinter as tk

        import gui

        cls.tk = tk
        cls.mod = gui
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.app = gui.ChrysanthemumApp(cls.root, poll_ms=20)
        cls.root.update()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.app is not None:
            cls.app.close()
        cls.app = None
        cls.root = None

    def setUp(self) -> None:
        self.temp = Path(tempfile.mkdtemp(prefix="ji-gui-", dir=PROJECT_ROOT))
        self.addCleanup(shutil.rmtree, self.temp, True)

    def tearDown(self) -> None:
        selection = self.app.tree.selection()
        if selection:
            self.app.tree.selection_remove(*selection)
        self.root.update()

    def pump_until(self, condition, timeout: float = 45.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.root.update()
            if condition():
                return
            time.sleep(0.015)
        self.fail("window did not reach expected state in time")

    def wait_done(self, expected_paths: int) -> None:
        self.pump_until(lambda: self.app._finished and len(self.app._predictions) >= expected_paths)
        self.root.update()

    def test_single_image_shows_five_candidates(self) -> None:
        sample = PROJECT_ROOT / "test" / "01_huangse_pingban" / "01_huangse_pingban_043.jpg"
        self.app.open_source(sample)
        self.wait_done(1)
        prediction = self.app._predictions[sample.resolve()]
        self.assertTrue(prediction.ok)
        candidates = self.app.candidates
        for index in range(5):
            candidate = prediction.candidates[index]
            row = candidates.rows[index]
            self.assertEqual(row["rank"].cget("text"), f"Top{index + 1}")
            self.assertEqual(row["group"].cget("text"), candidate.label)
            self.assertEqual(row["key"].cget("text"), candidate.class_key)
            self.assertEqual(row["score"].cget("text"), format_confidence(candidate.confidence))
        self.assertEqual(candidates.group.cget("text"), prediction.top1.label)
        self.assertEqual(candidates.key.cget("text"), prediction.top1.class_key)
        self.assertEqual(len(self.app._predictions), 1)
        self.assertEqual(self.app.tree.item("1", "values")[1], sample.name)
        self.assertEqual(self.app.progress.cget("value"), 100)

    def test_batch_with_good_and_bad_images_then_empty_folder(self) -> None:
        folder = self.temp / "batch"
        folder.mkdir()
        nested = folder / "nested"
        nested.mkdir()
        src = PROJECT_ROOT / "test"
        first = folder / "01_good_a.jpg"
        second = nested / "02_good_b.jpg"
        third = folder / "zz_broken.jpg"
        shutil.copyfile(src / "01_huangse_pingban" / "01_huangse_pingban_043.jpg", first)
        shutil.copyfile(src / "02_baise_guanban" / "02_baise_guanban_043.jpg", second)
        third.write_bytes(b"broken")
        self.app.open_source(folder)
        self.wait_done(3)
        rows = self.app.tree.get_children()
        ordered = [self.app._path_by_index[int(row)] for row in rows]
        self.assertEqual(ordered, [first.resolve(), second.resolve(), third.resolve()])
        self.assertEqual(tuple(rows), ("1", "2", "3"))
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(self.app._predictions), 3)
        self.assertTrue(self.app._predictions[first.resolve()].ok)
        self.assertTrue(self.app._predictions[second.resolve()].ok)
        self.assertFalse(self.app._predictions[third.resolve()].ok)
        self.assertEqual(self.app._predictions[first.resolve()].top1.class_key, "01_huangse_pingban")
        self.assertEqual(self.app._predictions[second.resolve()].top1.class_key, "02_baise_guanban")
        failed_row = self.app.tree.item(rows[2], "values")
        self.assertEqual(failed_row[2], "读取失败")
        self.assertEqual(self.app.tree.item(rows[2], "tags")[0], "error")
        self.assertEqual(self.app._selected_path, first.resolve())
        second_row = rows[1]
        self.app.tree.selection_set(second_row)
        self.app.tree.event_generate("<<TreeviewSelect>>")
        self.root.update()
        self.assertEqual(self.app._selected_path, second.resolve())
        second_prediction = self.app._predictions[second.resolve()]
        self.assertEqual(self.app.candidates.group.cget("text"), second_prediction.top1.label)
        self.assertEqual(self.app.candidates.key.cget("text"), second_prediction.top1.class_key)
        self.assertEqual(self.app.preview_caption.cget("text"), "nested/02_good_b.jpg")
        self.assertEqual(self.app.preview_counter.cget("text"), "第 2 / 3 张")
        self.assertEqual(self.app.progress.cget("value"), 100)
        self.assertIn("成功 2", self.app.summary.cget("text"))
        self.assertIn("失败 1", self.app.summary.cget("text"))
        self.app.tree.selection_set(rows[2])
        self.app.tree.event_generate("<<TreeviewSelect>>")
        self.root.update()
        self.assertEqual(self.app._selected_path, third.resolve())
        self.assertIn("无法读取", self.app.error_message.cget("text"))

    def test_invalid_sources_show_error_and_clear_previous_rows(self) -> None:
        sample = PROJECT_ROOT / "test" / "01_huangse_pingban" / "01_huangse_pingban_043.jpg"
        self.app.open_source(sample)
        self.wait_done(1)
        self.assertEqual(len(self.app.tree.get_children()), 1)
        self.app.open_source(self.temp)
        self.root.update()
        self.assertEqual(len(self.app.tree.get_children()), 0)
        self.assertIn("没有支持", self.app.error_message.cget("text"))
        self.assertEqual(self.app.status.cget("fg"), "#91452B")
        note = self.temp / "note.txt"
        note.write_text("plain text", encoding="utf-8")
        self.app.open_source(note)
        self.root.update()
        self.assertEqual(len(self.app.tree.get_children()), 0)
        self.assertIn("不支持该文件类型", self.app.error_message.cget("text"))
        self.assertEqual(str(self.app.rerun_button.cget("state")), "disabled")

    def test_rerun_same_source_after_success(self) -> None:
        sample = PROJECT_ROOT / "test" / "01_huangse_pingban" / "01_huangse_pingban_043.jpg"
        self.app.open_source(sample)
        self.wait_done(1)
        self.app.rerun()
        self.root.update()
        self.pump_until(lambda: self.app._finished and len(self.app._predictions) == 1 and self.app.tree.get_children())
        self.assertEqual(len(self.app.tree.get_children()), 1)
        self.assertTrue(self.app._predictions[sample.resolve()].ok)
        self.assertEqual(self.app.progress.cget("value"), 100)
        self.root.update()
        selection = self.app.tree.selection()
        if selection:
            self.app.tree.selection_remove(*selection)
        self.root.update()

    def test_cancel_during_model_load_ignores_old_job_and_finishes_new_source(self) -> None:
        import gui as gui_module

        real = self.app._predictor or gui_module.Predictor()
        started = threading.Event()
        release = threading.Event()

        def blocking_predictor(weights):
            started.set()
            if not release.wait(10):
                raise RuntimeError("test loader timed out")
            return real

        old = self.temp / "old.png"
        new = self.temp / "new.png"
        Image.new("RGB", (20, 20), "orange").save(old)
        Image.new("RGB", (20, 20), "blue").save(new)
        self.app._predictor = None
        try:
            with patch.object(gui_module, "Predictor", blocking_predictor):
                self.app.open_source(old)
                self.pump_until(started.is_set, timeout=5)
                self.app.open_source(new)
                release.set()
                self.wait_done(1)
            self.assertEqual(list(self.app._predictions), [new.resolve()])
            self.assertEqual(self.app.tree.item("1", "values")[1], "new.png")
            self.assertEqual(self.app._selected_path, new.resolve())
            self.assertIn("成功 1", self.app.summary.cget("text"))
        finally:
            release.set()
            self.app._predictor = real

    def test_cancel_during_inference_ignores_old_job_and_finishes_new_source(self) -> None:
        import gui as gui_module

        real = self.app._predictor or gui_module.Predictor()
        started = threading.Event()
        release = threading.Event()

        class BlockingPredictor:
            def __init__(self, inner):
                self.inner = inner
                self.calls = 0

            def predict(self, images):
                self.calls += 1
                if self.calls == 1:
                    started.set()
                    if not release.wait(10):
                        raise RuntimeError("test inference timed out")
                return self.inner.predict(images)

        wrapper = BlockingPredictor(real)
        old = self.temp / "old.png"
        new = self.temp / "new.png"
        Image.new("RGB", (20, 20), "orange").save(old)
        Image.new("RGB", (20, 20), "blue").save(new)
        self.app._predictor = wrapper
        try:
            self.app.open_source(old)
            self.pump_until(started.is_set, timeout=5)
            self.app.open_source(new)
            release.set()
            self.wait_done(1)
            self.assertEqual(list(self.app._predictions), [new.resolve()])
            self.assertEqual(self.app.tree.item("1", "values")[1], "new.png")
            self.assertEqual(self.app._selected_path, new.resolve())
            self.assertIn("成功 1", self.app.summary.cget("text"))
            self.assertEqual(wrapper.calls, 2)
        finally:
            release.set()
            self.app._predictor = real

    def test_first_inference_failure_then_success_updates_preview(self) -> None:
        import gui as gui_module

        real = self.app._predictor or gui_module.Predictor()

        class FirstFailsPredictor:
            def __init__(self, inner):
                self.inner = inner

            def predict(self, images):
                if any(image.width == 10 for image in images):
                    raise RuntimeError("simulated first failure")
                return self.inner.predict(images)

        first = self.temp / "a_first.png"
        second = self.temp / "b_second.png"
        Image.new("RGB", (10, 20), "orange").save(first)
        Image.new("RGB", (20, 20), "blue").save(second)
        self.app._predictor = FirstFailsPredictor(real)
        try:
            self.app.open_source(self.temp)
            self.wait_done(2)
            self.assertEqual(self.app._selected_path, second.resolve())
            self.assertEqual(self.app._previewed_path, second.resolve())
            self.assertEqual(self.app.preview_caption.cget("text"), "b_second.png")
            self.assertEqual(self.app.preview_counter.cget("text"), "第 2 / 2 张")
            self.assertEqual(
                self.app.candidates.group.cget("text"),
                self.app._predictions[second.resolve()].top1.label,
            )
            self.assertEqual(self.app.tree.item("1", "values")[2], "推理失败")
            self.assertEqual(
                self.app.tree.item("2", "values")[2],
                self.app._predictions[second.resolve()].top1.label,
            )
        finally:
            self.app._predictor = real

    def test_missing_weights_show_error_and_allow_rerun(self) -> None:
        import gui as gui_module

        real = self.app._predictor or gui_module.Predictor()
        original_weights = self.app._weights
        sample = PROJECT_ROOT / "test" / "01_huangse_pingban" / "01_huangse_pingban_043.jpg"
        self.app._weights = self.temp / "missing.pt"
        self.app._predictor = None
        try:
            self.app.open_source(sample)
            self.pump_until(lambda: self.app._finished and self.app._active_job is None, timeout=10)
            self.assertIn("找不到模型权重", self.app.error_message.cget("text"))
            self.assertEqual(self.app.status.cget("fg"), "#91452B")
            self.assertEqual(str(self.app.rerun_button.cget("state")), "normal")
            self.assertEqual(len(self.app.tree.get_children()), 1)
            self.assertEqual(self.app.tree.item("1", "values")[2], "未完成")
            self.assertIn("未完成 1", self.app.summary.cget("text"))
            self.assertEqual(self.app.progress.cget("value"), 0)
            self.app.tree.selection_set("1")
            self.app.tree.event_generate("<<TreeviewSelect>>")
            self.root.update()
            self.assertEqual(self.app.error_title.cget("text"), "模型加载或识别中断")
            self.assertIn("找不到模型权重", self.app.error_message.cget("text"))
        finally:
            self.app._weights = original_weights
            self.app._predictor = real
