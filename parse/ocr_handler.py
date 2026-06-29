"""
OCR 处理模块（可选扩展）
处理扫描件 PDF 的文字识别。

NOTE: 当前版本为占位实现。
- PaddleOCR 安装较大(~1GB)，需要 `pip install paddlepaddle paddleocr`
- 对于扫描件处理策略：
  1. 先用 PyMuPDF 判断页面是否有文本层
  2. 文本页直接提取；纯图片页用 OCR
  3. OCR 结果附带置信度，低置信度标记为需人工复核
"""
from typing import Optional
from loguru import logger

OCR_AVAILABLE = False
try:
    # import paddleocr  # 取消注释以启用 PaddleOCR
    # OCR_AVAILABLE = True
    pass
except ImportError:
    pass


class OCRHandler:
    """
    OCR 处理器接口。

    设计思路：
    - 判断 PDF 页面是否为扫描件（无文本层）
    - 对扫描件调用 OCR
    - OCR 结果保留位置、置信度信息
    """

    def __init__(self, language: str = "ch"):
        self.language = language
        logger.info(f"OCR Handler initialized (available: {OCR_AVAILABLE})")

    def is_scanned_page(self, page_text: str, threshold: int = 20) -> bool:
        """
        判断页面是否是扫描件。
        如果页面文本少于 threshold 个字符，认为是扫描件。
        """
        text_stripped = page_text.strip()
        return len(text_stripped) < threshold

    def process_page(self, image_path: str) -> list:
        """
        OCR 识别单页图片。

        Returns:
            list[dict]: [{"text": "...", "confidence": 0.95, "bbox": [...]}]
        """
        if not OCR_AVAILABLE:
            logger.warning(
                "PaddleOCR not available. Install with: pip install paddlepaddle paddleocr"
            )
            return []

        # 伪代码，实际启用时取消注释
        # ocr = paddleocr.PaddleOCR(lang=self.language, use_angle_cls=True)
        # result = ocr.ocr(image_path)
        # ...
        return []

    def get_ocr_statistics(self, results: list) -> dict:
        """计算 OCR 置信度统计"""
        if not results:
            return {"avg_confidence": 0, "low_conf_count": 0, "total_boxes": 0}

        confidences = [r[1][1] for r in results for r in r]  # PaddleOCR output structure
        avg = sum(confidences) / len(confidences) if confidences else 0
        low_conf = sum(1 for c in confidences if c < 0.7)

        return {
            "avg_confidence": round(avg, 4),
            "low_conf_count": low_conf,
            "total_boxes": len(confidences),
        }
