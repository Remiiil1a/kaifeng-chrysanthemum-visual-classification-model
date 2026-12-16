"""开封菊花识别界面的只读推理核心。"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import BEST_WEIGHTS, IMAGE_EXTS, ROOT, setup_env  # noqa: E402
from gui_labels import label_for  # noqa: E402

IMAGE_SUFFIXES = tuple(dict.fromkeys((*IMAGE_EXTS, ".bmp", ".webp", ".tif", ".tiff")))
IMAGE_TYPE_LABEL = "JPG、JPEG、PNG、BMP、WebP、TIFF"


class InputError(ValueError):
    """输入来源或文件不能满足识别要求。"""


@dataclass(frozen=True)
class Candidate:
    rank: int
    class_key: str
    label: str
    confidence: float

    @property
    def percent(self) -> float:
        return self.confidence * 100


@dataclass(frozen=True)
class Prediction:
    path: Path
    candidates: tuple[Candidate, ...] = ()
    error: str | None = None
    read_failed: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.candidates)

    @property
    def top1(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None

    @property
    def top5(self) -> tuple[Candidate, ...]:
        return self.candidates[:5]


def _is_supported(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def list_images(target: str | Path) -> list[Path]:
    """把文件或文件夹展开为待识别图片，按相对路径排序；不递归跟随符号链接。"""
    source = Path(target).expanduser()
    if not source.exists():
        raise InputError("找不到所选的图片或文件夹。")
    if source.is_file():
        paths = [source]
    elif source.is_dir():
        try:
            paths = [p for p in source.rglob("*") if _is_supported(p)]
        except OSError as exc:
            raise InputError(f"无法读取所选文件夹：{_error_text(exc)}") from exc
        if not paths:
            raise InputError("该文件夹及其子文件夹中没有支持的图片。")
    else:
        raise InputError("所选位置不是可识别的图片或文件夹。")

    images: list[Path] = []
    for item in paths:
        path = item.resolve()
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise InputError(f"不支持该文件类型：{path.name}。请选择图片文件或包含图片的文件夹。")
        images.append(path)
    return sorted(images, key=lambda p: p.as_posix().casefold())


def load_image(path: str | Path) -> Image.Image:
    """只在内存中转成 RGB，处理 EXIF 方向；不写回输入文件。"""
    with Image.open(path) as opened:
        oriented = ImageOps.exif_transpose(opened)
        return oriented.convert("RGB")


def format_confidence(confidence: float) -> str:
    """用百分数表达置信度，同时保留小概率候选的有效数字。"""
    percent = confidence * 100
    if percent >= 10:
        return f"{percent:.2f}%"
    if percent >= 1:
        return f"{percent:.3f}%"
    if percent >= 0.01:
        return f"{percent:.4f}%"
    return f"{percent:.3e}%"


def _error_text(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    if len(text) > 180:
        text = text[:177] + "..."
    return text or type(exc).__name__


class Predictor:
    """真实 Ultralytics 权重；模型延迟到第一个识别任务加载。"""

    def __init__(self, weights: str | Path = BEST_WEIGHTS) -> None:
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到模型权重：{path.name}。请保留项目中的 results/runs/chrys_yolo26n/weights/best.pt。"
            )
        self.weights = path
        # 界面不联网：关闭 Ultralytics 的联网检测与依赖自动安装。
        os.environ["YOLO_AUTOINSTALL"] = "0"
        os.environ["YOLO_OFFLINE"] = "1"
        os.environ["ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS"] = "1"
        os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".yolo_config")
        setup_env()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(f"缺少模型依赖 {exc.name}，请在项目虚拟环境中启动。") from exc
        self._model = YOLO(str(path))
        self.names: dict[int, str] = {int(key): str(value) for key, value in self._model.names.items()}

    def predict(self, images: Sequence[Image.Image]) -> list[tuple[Candidate, ...]]:
        results = self._model(list(images), imgsz=224, verbose=False)
        if len(results) != len(images):
            raise RuntimeError("模型返回的结果数量与输入图片数量不一致。")
        return [self._candidates(result) for result in results]

    def _candidates(self, result) -> tuple[Candidate, ...]:
        probs = getattr(result, "probs", None)
        if probs is None:
            raise RuntimeError("模型结果缺少类别概率。")
        top_indices = list(probs.top5[:5])
        top_scores = list(probs.top5conf[:5])
        if len(top_indices) != len(top_scores):
            raise RuntimeError("模型返回的候选索引与置信度数量不一致。")
        pairs: list[tuple[int, float]] = []
        for index, score in zip(top_indices, top_scores):
            class_key = self.names.get(int(index))
            value = float(score.item() if hasattr(score, "item") else score)
            if class_key is None or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise RuntimeError("模型类别映射或置信度数据不符合预期。")
            pairs.append((int(index), value))
        if not pairs:
            raise RuntimeError("模型没有返回候选类别。")
        pairs.sort(key=lambda pair: pair[1], reverse=True)
        return tuple(
            Candidate(rank, self.names[index], label_for(self.names[index]), value)
            for rank, (index, value) in enumerate(pairs, start=1)
        )


ResultCallback = Callable[[Prediction], None]


def recognize(
    paths: Iterable[Path],
    *,
    weights: str | Path = BEST_WEIGHTS,
    batch_size: int = 4,
    on_result: ResultCallback | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    on_model_loaded: Callable[[], None] | None = None,
    predictor: Predictor | None = None,
) -> list[Prediction]:
    """逐张产出候选；单张解码失败或批量推理失败时标错，不影响其他图。"""
    paths = [Path(path) for path in paths]
    if not paths:
        raise InputError("没有待识别的图片。")
    result_callback = on_result or (lambda _result: None)
    cancelled = is_cancelled or (lambda: False)
    if cancelled():
        return []
    model = predictor or Predictor(weights)
    if cancelled():
        return []
    if on_model_loaded is not None:
        on_model_loaded()

    pending: list[tuple[Path, Image.Image]] = []
    results: list[Prediction] = []

    def emit(prediction: Prediction) -> None:
        results.append(prediction)
        result_callback(prediction)

    def flush() -> None:
        if not pending:
            return
        try:
            try:
                outputs = list(model.predict([image for _, image in pending]))
                if len(outputs) != len(pending):
                    raise RuntimeError("模型返回的结果数量与输入图片数量不一致。")
            except Exception:
                if cancelled():
                    return
                # 批量失败时回退到单张；单张的异常仅影响自身。
                for path, image in pending:
                    if cancelled():
                        return
                    try:
                        single = list(model.predict([image]))
                        if cancelled():
                            return
                        if len(single) != 1:
                            raise RuntimeError("单张推理返回的结果数量不正确。")
                        candidates = single[0]
                    except Exception:
                        emit(Prediction(path, error="模型推理失败，请确认显存充足后重试。"))
                    else:
                        emit(Prediction(path, candidates=candidates))
            else:
                if cancelled():
                    return
                for (path, _), candidates in zip(pending, outputs):
                    if cancelled():
                        return
                    emit(Prediction(path, candidates=candidates))
        finally:
            pending.clear()

    for path in paths:
        if cancelled():
            break
        try:
            image = load_image(path)
        except Exception as exc:
            emit(Prediction(path, error=f"无法读取图片：{_error_text(exc)}", read_failed=True))
            continue
        pending.append((path, image))
        if len(pending) >= max(1, int(batch_size)):
            if cancelled():
                break
            flush()
    else:
        if pending and not cancelled():
            flush()
    return results
