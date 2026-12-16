"""用户可见的中文文案，便于统一修改和审阅。"""

from __future__ import annotations

TITLE = "开封菊花识别"
SUBTITLE = "本地模型 · 选择图片或文件夹，查看 Top1–Top5 分组候选"
BADGE = "本地推理  ·  图片只读"
CHOOSE_IMAGE = "选择图片"
CHOOSE_FOLDER = "选择文件夹"
RERUN = "重新识别"
NO_SOURCE = "尚未选择图片或文件夹"
PREVIEW_TITLE = "图片预览"
PREVIEW_EMPTY = "尚未选择"
PREVIEW_CAPTION = "选择图片后可在此查看原图"
RESULT_TITLE = "识别结果"
RESULT_TAG = "Top1–Top5 候选"
BATCH_TITLE = "批次清单"
BATCH_HINT = "点击一行切换预览与结果"
BATCH_EMPTY = "尚未选择"
FOOTER_READY = "请选择图片或包含图片的文件夹"
COLUMNS = ("序号", "文件", "首选候选 · Top1", "模型置信度")
LOADING_TITLE = "正在识别…"
LOADING_MODEL = "正在加载本地模型并读取图片，请稍候。"
LOADING_ANALYZE = "正在分析图片并生成 Top1–Top5 候选。"
LOADING_IMAGE = "正在识别这张图片，完成后将在这里显示 Top1–Top5 候选。"
WAITING = "等待识别"
RUNNING = "识别中…"
PENDING_WORD = "未完成"
READ_ERROR = "读取失败"
INFER_ERROR = "推理失败"
MODEL_LOAD_ERROR_TITLE = "模型加载或识别中断"
BAD_SOURCE_TITLE = "无法识别所选来源"
BAD_IMAGE_TITLE = "这张图片未能识别"
NO_SUCCESS_TITLE = "没有成功识别的图片"
MODEL_ERROR_DEFAULT = "请重试，或检查模型与运行环境。"
EMPTY_BATCH = "未加载批次"
F5_HINT = "F5：重新识别当前来源"


def count_text(total: int, done: int) -> str:
    return f"共 {total} 张 · 已完成 {done} / {total}"


def summary_text(total: int, success: int, failed: int, done: bool = True) -> str:
    if done:
        return f"共 {total} 张 · 成功 {success} · 失败 {failed}"
    return f"共 {total} 张 · 已完成 {success + failed} / {total} · 成功 {success} · 失败 {failed}"


def progress_text(done: int, total: int) -> str:
    return f"正在识别 {done} / {total}…"


def done_text(success: int, failed: int) -> tuple[str, str]:
    if failed == 0:
        return f"识别完成：{success} 张图片的 Top1–Top5 候选已生成。", "success"
    if success == 0:
        return f"识别完成：{failed} 张图片未能识别，请查看错误详情。", "error"
    return f"识别完成：成功 {success} 张，失败 {failed} 张。", "error"


def interrupted_text(total: int, returned: int) -> str:
    return f"共 {total} 张 · 已返回 {returned} · 未完成 {total - returned}"


def preview_position(pos: int | None, total: int) -> str:
    return f"第 {pos} / {total} 张" if pos else "预览"


def missing_image(prediction) -> str:
    if prediction.read_failed:
        return READ_ERROR
    return INFER_ERROR
