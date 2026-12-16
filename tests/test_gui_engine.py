"""识别核心回归测试：真实权重、真实照片与工作区内临时输入。"""

from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import torch
from PIL import Image

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))

from common import ROOT  # noqa: E402
from gui_engine import (  # noqa: E402
    Candidate,
    InputError,
    Predictor,
    format_confidence,
    list_images,
    load_image,
    recognize,
)
from gui_labels import CLASS_NAMES, label_for  # noqa: E402


class LabelTests(unittest.TestCase):
    def test_registered_names_are_unique_and_explicit(self) -> None:
        self.assertEqual(len(CLASS_NAMES), 10)
        self.assertEqual(len(set(CLASS_NAMES.values())), 10)
        self.assertEqual(CLASS_NAMES["01_huangse_pingban"], "黄色平瓣")
        self.assertEqual(CLASS_NAMES["10_hongse_sheban"], "红色舌瓣")

    def test_unknown_key_never_becomes_a_known_group(self) -> None:
        text = label_for("99_test")
        self.assertIn("未登记", text)
        self.assertIn("99_test", text)
        self.assertNotIn(text, CLASS_NAMES.values())


class ConfidenceFormattingTests(unittest.TestCase):
    def test_tiny_scores_keep_significant_digits(self) -> None:
        self.assertEqual(format_confidence(0.9876), "98.76%")
        self.assertEqual(format_confidence(0.0125), "1.250%")
        self.assertEqual(format_confidence(0.0000478), "4.780e-03%")
        self.assertEqual(format_confidence(0.00000007346), "7.346e-06%")


class DiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = Path(tempfile.mkdtemp(prefix="识别测试-", dir=ROOT))
        self.addCleanup(shutil.rmtree, self.temp, True)

    def test_nested_directory_is_sorted_and_unsupported_files_ignored(self) -> None:
        (self.temp / "b").mkdir()
        (self.temp / "a").mkdir()
        for rel in ("z.JPG", "b/a.png", "a/1.webp", "a/B.jpeg"):
            Image.new("RGB", (8, 8), "yellow").save(self.temp / rel)
        (self.temp / "notes.txt").write_text("not an image", encoding="utf-8")
        actual = list_images(self.temp)
        paths = [p.relative_to(self.temp.resolve()).as_posix() for p in actual]
        self.assertEqual(paths, ["a/1.webp", "a/B.jpeg", "b/a.png", "z.JPG"])

    def test_empty_directory_and_unsupported_single_file_are_rejected(self) -> None:
        with self.assertRaisesRegex(InputError, "没有支持"):
            list_images(self.temp)
        note = self.temp / "说明.txt"
        note.write_text("not an image", encoding="utf-8")
        with self.assertRaisesRegex(InputError, "不支持该文件类型"):
            list_images(note)
        with self.assertRaisesRegex(InputError, "找不到"):
            list_images(self.temp / "不存在.jpg")

    def test_exif_orientation_is_applied_without_touching_input(self) -> None:
        path = self.temp / "portrait.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.new("RGB", (40, 20), "orange").save(path, exif=exif)
        before = path.read_bytes()
        loaded = load_image(path)
        self.assertEqual(loaded.size, (20, 40))
        self.assertEqual(loaded.mode, "RGB")
        self.assertEqual(path.read_bytes(), before)

    def test_bad_jpeg_reports_own_error_but_other_image_survives(self) -> None:
        good = self.temp / "good.png"
        bad = self.temp / "bad.jpg"
        Image.new("RGB", (20, 20), "orange").save(good)
        bad.write_bytes(b"not a jpeg")
        paths = list_images(self.temp)
        report: list[tuple[Path, bool]] = []
        fixture = Predictor()
        results = recognize(
            paths,
            predictor=fixture,
            batch_size=1,
            on_result=lambda prediction: report.append((prediction.path, prediction.ok)),
        )
        self.assertEqual(results[0].path, bad)
        self.assertFalse(results[0].ok)
        self.assertIn("无法读取图片", results[0].error)
        self.assertTrue(results[0].read_failed)
        self.assertFalse(results[1].read_failed)
        self.assertIsNone(results[0].top1)
        self.assertEqual(results[1].path, good.resolve())
        self.assertTrue(results[1].ok)
        self.assertEqual(report, [(bad.resolve(), False), (good.resolve(), True)])


class BrokenBatchPredictor:
    def predict(self, images: list[Image.Image]) -> list[tuple[Candidate, ...]]:
        if len(images) > 1:
            raise RuntimeError("simulated multi-image failure")
        if images[0].width == 10:
            raise RuntimeError("simulated single-image failure")
        if images[0].width == 12:
            return []
        return [(Candidate(1, "01_huangse_pingban", "黄色平瓣", 0.75),)]


class FallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = Path(tempfile.mkdtemp(prefix="识别分批-", dir=ROOT))
        self.addCleanup(shutil.rmtree, self.temp, True)

    def test_batch_failure_falls_back_per_image(self) -> None:
        for name in ("a.png", "b.png"):
            Image.new("RGB", (10 if name == "a.png" else 20, 20), "orange").save(self.temp / name)
        for name, width in (("c.png", 12), ("d.png", 20)):
            Image.new("RGB", (width, 20), "orange").save(self.temp / name)
        results = recognize(list_images(self.temp), predictor=BrokenBatchPredictor())
        self.assertEqual([r.path.name for r in results], ["a.png", "b.png", "c.png", "d.png"])
        self.assertEqual(results[0].error, "模型推理失败，请确认显存充足后重试。")
        self.assertEqual(len(results[0].candidates), 0)
        self.assertTrue(results[1].ok)
        self.assertEqual(results[1].top1.label, "黄色平瓣")
        self.assertEqual(results[2].error, "模型推理失败，请确认显存充足后重试。")
        self.assertTrue(results[3].ok)

    def test_empty_list_and_missing_weights_explain_the_problem(self) -> None:
        with self.assertRaisesRegex(InputError, "没有待识别"):
            recognize([], predictor=BrokenBatchPredictor())
        with self.assertRaisesRegex(FileNotFoundError, "找不到模型权重"):
            Predictor(self.temp / "missing.pt")


class CancellationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = Path(tempfile.mkdtemp(prefix="识别取消-", dir=ROOT))
        self.addCleanup(shutil.rmtree, self.temp, True)
        for name in ("a.png", "b.png"):
            Image.new("RGB", (20, 20), "orange").save(self.temp / name)

    def test_cancel_during_failed_batch_skips_single_fallbacks(self) -> None:
        cancel = threading.Event()
        calls: list[int] = []

        class Predictor:
            def predict(self, images):
                calls.append(len(images))
                cancel.set()
                raise RuntimeError("cancelled batch")

        emitted: list[Prediction] = []
        results = recognize(
            list_images(self.temp),
            predictor=Predictor(),
            batch_size=2,
            is_cancelled=cancel.is_set,
            on_result=emitted.append,
        )
        self.assertEqual(calls, [2])
        self.assertEqual(results, [])
        self.assertEqual(emitted, [])

    def test_cancel_during_successful_batch_discards_results(self) -> None:
        cancel = threading.Event()
        calls: list[int] = []

        class Predictor:
            def predict(self, images):
                calls.append(len(images))
                cancel.set()
                return [(Candidate(1, "01_huangse_pingban", "黄色平瓣", 0.75),) for _ in images]

        results = recognize(
            list_images(self.temp),
            predictor=Predictor(),
            batch_size=2,
            is_cancelled=cancel.is_set,
        )
        self.assertEqual(calls, [2])
        self.assertEqual(results, [])


class ModelContractTests(unittest.TestCase):
    def test_invalid_scores_and_mismatched_indices_are_rejected(self) -> None:
        from types import SimpleNamespace

        predictor = object.__new__(Predictor)
        predictor.names = {0: "01_huangse_pingban", 1: "02_baise_guanban"}
        good = SimpleNamespace(top5=torch.tensor([1, 0]), top5conf=torch.tensor([0.6, 0.4]))
        candidates = predictor._candidates(SimpleNamespace(probs=good))
        self.assertEqual([c.class_key for c in candidates], ["02_baise_guanban", "01_huangse_pingban"])
        for actual, expected in zip([c.confidence for c in candidates], [0.6, 0.4]):
            self.assertAlmostEqual(actual, expected, places=6)
        for probs in (
            SimpleNamespace(top5=torch.tensor([1]), top5conf=torch.tensor([0.6, 0.4])),
            SimpleNamespace(top5=torch.tensor([1, 0]), top5conf=torch.tensor([float("nan"), 0.4])),
            SimpleNamespace(top5=torch.tensor([1, 99]), top5conf=torch.tensor([0.6, 0.4])),
            SimpleNamespace(top5=torch.tensor([1, 0]), top5conf=torch.tensor([0.6, -0.4])),
            SimpleNamespace(top5=torch.tensor([], dtype=torch.int64), top5conf=torch.tensor([])),
        ):
            with self.assertRaises(RuntimeError):
                predictor._candidates(SimpleNamespace(probs=probs))

    def test_offline_load_does_not_resolve_network_names(self) -> None:
        import socket
        from unittest.mock import patch

        with patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS lookup attempted")):
            predictor = Predictor()
        self.assertEqual(len(predictor.names), 10)


class RealWeight(unittest.TestCase):
    predictor: Predictor

    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = Predictor()

    def test_model_contract_ten_classes_and_top5_shape(self) -> None:
        model = self.predictor
        self.assertEqual(len(model.names), 10)
        self.assertEqual(set(model.names.values()), set(CLASS_NAMES))
        samples = sorted((ROOT / "test").glob("*/*.jpg"))[:2]
        self.assertEqual(len(samples), 2)
        images = [load_image(path) for path in samples]
        outputs = model.predict(images)
        self.assertEqual(len(outputs), 2)
        for path, candidates in zip(samples, outputs):
            self.assertEqual(len(candidates), 5)
            self.assertEqual([c.rank for c in candidates], [1, 2, 3, 4, 5])
            scores = [c.confidence for c in candidates]
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertTrue(all(0.0 <= score <= 1.0 for score in scores))
            for candidate in candidates:
                self.assertEqual(candidate.label, label_for(candidate.class_key))
                self.assertIn(candidate.class_key, model.names.values())

        # 用最高概率核对界面首个候选，不依赖硬编码类别索引。
        image = images[0]
        batch_results = model._model([images[0]], imgsz=224, verbose=False)
        probs = batch_results[0].probs
        expected_index = int(torch.argmax(probs.data).item())
        self.assertEqual(expected_index, probs.top5[0])
        self.assertEqual(outputs[0][0].class_key, model.names[expected_index])
        self.assertAlmostEqual(outputs[0][0].confidence, float(probs.top1conf.item()), places=6)
