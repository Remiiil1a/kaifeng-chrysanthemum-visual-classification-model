"""界面展示用的中文类别名，与模型键名分开维护。"""

from __future__ import annotations

CLASS_NAMES: dict[str, str] = {
    "01_huangse_pingban": "黄色平瓣",
    "02_baise_guanban": "白色管瓣",
    "03_lvse_jiban": "绿色畸瓣",
    "04_fense_pingban": "粉色平瓣",
    "05_hongse_qiuxing": "红色球型",
    "06_fuse_feiwu": "复色飞舞",
    "07_huangse_guanban": "黄色管瓣",
    "08_fense_chiban": "粉色匙瓣",
    "09_huangse_qiuxing": "黄色球型",
    "10_hongse_sheban": "红色舌瓣",
}


def label_for(class_key: str) -> str:
    """返回登记过的中文分组名；未知键明确标注，不改写成已有的类别。"""
    return CLASS_NAMES.get(class_key, f"未登记类别（{class_key}）")
