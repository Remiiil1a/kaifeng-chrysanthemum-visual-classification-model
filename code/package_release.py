"""Build the submission archive with code, GUI, results, docs, and datasets."""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "dist" / "2510160232_朱格非_开封菊花视觉分类_代码包.zip"
INCLUDE_DIRS = ("train", "val", "test", "code", "results", "docs", "tests")
INCLUDE_FILES = ("README.md", "labels.csv", "启动识别.cmd")
EXCLUDE_DIR_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".cache", ".tmp"}
EXCLUDE_NAMES = {"last.pt", "thumbs.db", ".ds_store", "requirements-cpu.txt"}


def _is_included(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
        return False
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    if path.name.lower() in EXCLUDE_NAMES:
        return False
    if path.suffix.lower() == ".pt" and path.name != "best.pt":
        return False
    return True


def collect_files(root: Path = ROOT) -> list[Path]:
    files: list[Path] = []
    for dirname in INCLUDE_DIRS:
        base = root / dirname
        if not base.is_dir():
            raise FileNotFoundError(f"缺少目录：{dirname}")
        for path in sorted(base.rglob("*")):
            if path.is_file() and _is_included(path, root):
                files.append(path)
    for name in INCLUDE_FILES:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少文件：{name}")
        files.append(path)
    return sorted(set(files), key=lambda path: path.relative_to(root).as_posix())


def build_archive(output: Path = DEFAULT_OUTPUT, root: Path = ROOT) -> tuple[int, int, int]:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    files = collect_files(root)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
            for path in files:
                archive.write(path, path.relative_to(root).as_posix())
        with zipfile.ZipFile(tmp) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise RuntimeError(f"归档校验失败：{bad}")
            entries = len(archive.infolist())
        os.replace(tmp, output)
    finally:
        if tmp.exists():
            tmp.unlink()
    return entries, output.stat().st_size, sum(path.stat().st_size for path in files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打包代码、GUI、结果、文档与 train/val/test 数据集")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出 ZIP 路径")
    args = parser.parse_args(argv)
    entries, size, raw = build_archive(args.output)
    print(f"归档：{args.output}")
    print(f"文件数：{entries}")
    print(f"原始大小：{raw / 1024 / 1024:.1f} MB")
    print(f"归档大小：{size / 1024 / 1024:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
