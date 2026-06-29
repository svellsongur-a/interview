"""
PDF 文档解析引擎：
- 文本 + 页码提取 (PyMuPDF)
- 表格提取 (pdfplumber)
- 章节/标题检测
- 结构化输出
"""
import json
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict
from loguru import logger

try:
    import fitz  # PyMuPDF
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    logger.warning("PyMuPDF not installed. PDF parsing disabled.")

try:
    import pdfplumber
    PDFPLUMBER_SUPPORT = True
except ImportError:
    PDFPLUMBER_SUPPORT = False
    logger.warning("pdfplumber not installed. Table extraction disabled.")


@dataclass
class TableInfo:
    """表格信息"""
    page: int
    index_on_page: int  # 页面内第几个表格
    rows: list
    headers: Optional[list] = None
    raw_text: str = ""
    caption: Optional[str] = None


@dataclass
class TextBlock:
    """文本块"""
    page: int
    text: str
    bbox: tuple = ()  # (x0, y0, x1, y1)
    font_size: float = 0
    font_name: str = ""
    is_bold: bool = False
    block_type: str = "paragraph"  # heading, paragraph, table, list, etc.

    def to_dict(self):
        return asdict(self)


@dataclass
class PageInfo:
    """页面信息"""
    page_num: int
    text: str
    blocks: list = field(default_factory=list)
    tables: list = field(default_factory=list)
    width: float = 0
    height: float = 0

    def to_dict(self):
        d = asdict(self)
        d["blocks"] = [b.to_dict() if isinstance(b, TextBlock) else b for b in self.blocks]
        d["tables"] = [t if isinstance(t, dict) else asdict(t) for t in self.tables]
        return d


@dataclass
class DocumentStructure:
    """文档整体结构"""
    file_path: str
    total_pages: int
    title: Optional[str] = None
    pages: list = field(default_factory=list)  # list[PageInfo]
    sections: list = field(default_factory=list)  # 检测到的章节
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "file_path": self.file_path,
            "total_pages": self.total_pages,
            "title": self.title,
            "pages": [p.to_dict() if isinstance(p, PageInfo) else p for p in self.pages],
            "sections": self.sections,
            "metadata": self.metadata,
        }


class PDFParser:
    """
    PDF 解析器主类。
    使用 PyMuPDF 提取文本+结构，pdfplumber 补充表格解析。
    """

    def __init__(self):
        if not PDF_SUPPORT:
            raise ImportError(
                "PyMuPDF (fitz) required. Install with: pip install PyMuPDF"
            )

    def parse(self, file_path: str) -> DocumentStructure:
        """
        解析 PDF，返回结构化文档对象。
        """
        fp = Path(file_path)
        if not fp.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        logger.info(f"Parsing PDF: {file_path}")
        doc = fitz.open(file_path)
        doc_structure = DocumentStructure(
            file_path=str(fp),
            total_pages=len(doc),
            metadata=doc.metadata,
        )

        # 提取文档标题
        doc_structure.title = self._extract_title(doc)

        # 逐页解析文本和表格
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_info = self._parse_page(page, page_num + 1)  # 1-indexed

            # 使用 pdfplumber 补充表格
            if PDFPLUMBER_SUPPORT:
                tables = self._extract_tables_pdfplumber(file_path, page_num)
                page_info.tables.extend(tables)

            doc_structure.pages.append(page_info)

        # 检测章节结构
        doc_structure.sections = self._detect_sections(doc_structure)

        doc.close()
        logger.info(
            f"Parsed {doc_structure.total_pages} pages, "
            f"{len(doc_structure.sections)} sections, "
            f"{sum(len(p.tables) for p in doc_structure.pages)} tables"
        )

        return doc_structure

    def _parse_page(self, page: fitz.Page, page_num: int) -> PageInfo:
        """解析单页内容"""
        rect = page.rect
        page_info = PageInfo(
            page_num=page_num,
            text="",
            width=rect.width,
            height=rect.height,
        )

        # 使用 PyMuPDF 提取文本块（保留字体、字号、位置信息）
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
        full_text_parts = []

        for block in blocks:
            if block["type"] == 0:  # 文本块
                block_text = ""
                font_sizes = []
                font_names = []
                is_bold = False

                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        block_text += span["text"]
                        font_sizes.append(span.get("size", 0))
                        font_names.append(span.get("font", ""))
                        if span.get("flags", 0) & 2**3:  # Bold flag
                            is_bold = True

                block_text = block_text.strip()
                if not block_text:
                    continue

                avg_font_size = sum(font_sizes) / len(font_sizes) if font_sizes else 0
                primary_font = max(set(font_names), key=font_names.count) if font_names else ""

                # 判断块类型
                block_type = self._classify_block(block_text, avg_font_size, is_bold)

                text_block = TextBlock(
                    page=page_num,
                    text=block_text,
                    bbox=tuple(block.get("bbox", ())),
                    font_size=avg_font_size,
                    font_name=primary_font,
                    is_bold=is_bold,
                    block_type=block_type,
                )
                page_info.blocks.append(text_block)
                full_text_parts.append(block_text)

            elif block["type"] == 1:  # 图片块
                pass  # 图片内容在扩展中由 OCR 处理

        page_info.text = "\n".join(full_text_parts)
        return page_info

    def _classify_block(self, text: str, font_size: float, is_bold: bool) -> str:
        """根据文本特征判断块类型：heading / paragraph / list"""
        text_clean = text.strip()

        # 列表检测
        if re.match(r"^[\d一二三四五六七八九十]+[\.、)]\s", text_clean) or \
           re.match(r"^[\(（]\d+[）\)]", text_clean) or \
           text_clean.startswith(("- ", "• ", "· ")):
            return "list_item"

        # 标题检测（字号较大 + 粗体 + 以数字或汉字编号开头）
        heading_patterns = [
            r"^第[一二三四五六七八九十百\d]+[章节篇部]",
            r"^[一二三四五六七八九十]+[、．.]",
            r"^\d+[\.\、][\s]",
        ]
        if font_size > 14 and is_bold:
            return "heading"
        elif font_size > 12 and is_bold and len(text_clean) < 60:
            return "heading"
        elif any(re.match(p, text_clean) for p in heading_patterns):
            return "heading"
        elif is_bold and font_size >= 12 and len(text_clean) < 80:
            return "subheading"

        return "paragraph"

    def _extract_title(self, doc: fitz.Document) -> Optional[str]:
        """从文档元数据或第一页提取标题"""
        meta_title = doc.metadata.get("title", "").strip()
        if meta_title and len(meta_title) > 2:
            return meta_title

        # 从第一页第一个文本块提取
        if len(doc) > 0:
            page = doc[0]
            blocks = page.get_text("dict")["blocks"]
            for block in blocks:
                if block["type"] == 0:
                    for line in block.get("lines", []):
                        text = "".join(s["text"] for s in line.get("spans", [])).strip()
                        # 第一个有意义的文本块作为标题候选
                        if len(text) > 5 and len(text) < 200:
                            return text
                        break
                    break
        return None

    def _extract_tables_pdfplumber(self, file_path: str, page_num: int) -> list:
        """使用 pdfplumber 提取表格（0-indexed page）"""
        tables = []
        try:
            with pdfplumber.open(file_path) as pdf:
                if page_num < len(pdf.pages):
                    page = pdf.pages[page_num]
                    extracted = page.extract_tables()
                    for i, table_data in enumerate(extracted):
                        if table_data:
                            # 过滤空行
                            table_data = [row for row in table_data if any(cell for cell in row)]
                            if table_data:
                                headers = table_data[0] if len(table_data) > 0 else None
                                table = TableInfo(
                                    page=page_num + 1,  # 1-indexed
                                    index_on_page=i,
                                    rows=table_data,
                                    headers=headers,
                                    raw_text=self._table_to_text(table_data),
                                    caption=self._find_table_caption(table_data, page_num),
                                )
                                tables.append(table)
        except Exception as e:
            logger.warning(f"pdfplumber table extraction failed for page {page_num + 1}: {e}")

        return tables

    @staticmethod
    def _table_to_text(rows: list) -> str:
        """将表格转为文本表示"""
        texts = []
        for row in rows:
            texts.append(" | ".join(str(cell) if cell else "" for cell in row))
        return "\n".join(texts)

    @staticmethod
    def _find_table_caption(table_data: list, page_num: int) -> Optional[str]:
        """尝试找到表格标题"""
        if table_data and table_data[0]:
            first_row = "".join(str(c) for c in table_data[0] if c)
            if re.search(r"表[格\d]", first_row):
                return first_row
        return None

    def _detect_sections(self, doc: DocumentStructure) -> list:
        """检测文档章节结构"""
        sections = []
        for page in doc.pages:
            for block in page.blocks:
                if block.block_type in ("heading", "subheading"):
                    sections.append({
                        "title": block.text,
                        "page": block.page,
                        "level": 1 if block.block_type == "heading" else 2,
                        "font_size": block.font_size,
                    })
        return sections

    def save_structured_output(self, doc: DocumentStructure, output_path: Optional[str] = None):
        """保存结构化解析结果为 JSON"""
        if output_path is None:
            output_path = str(
                Path(doc.file_path).parent / f"{Path(doc.file_path).stem}_parsed.json"
            )
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(doc.to_dict(), f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"Structured output saved to: {output_path}")
        return output_path
