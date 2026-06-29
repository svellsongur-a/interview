"""
智能文档切分：按章节/段落/标题边界切分，携带页码和结构元数据
"""
import re
import json
from pathlib import Path
from typing import Optional
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import config
from parse.pdf_parser import DocumentStructure, PageInfo, TextBlock


class SemanticChunk:
    """切分后的语义块"""

    def __init__(
        self,
        text: str,
        page: int,
        chunk_index: int,
        section_title: str = "",
        block_type: str = "paragraph",
        metadata: Optional[dict] = None,
    ):
        self.text = text
        self.page = page
        self.chunk_index = chunk_index
        self.section_title = section_title
        self.block_type = block_type
        self.metadata = metadata or {}

    def to_dict(self) -> dict:
        return {
            "chunk_index": self.chunk_index,
            "text": self.text,
            "page": self.page,
            "section_title": self.section_title,
            "block_type": self.block_type,
            "metadata": self.metadata,
        }

    def __repr__(self):
        preview = self.text[:80].replace("\n", " ")
        return f"Chunk(p{self.page}, idx={self.chunk_index}) [{preview}...]"


class DocumentChunker:
    """
    语义感知的文档切分器。

    策略：
    1. 优先按章节/标题边界切分
    2. 由配置的 chunk_size/chunk_overlap 控制块大小
    3. 表格块单独保留，不切割
    4. 每个块携带 page/section 元数据
    """

    def __init__(self):
        self.chunk_size = config.chunk.chunk_size
        self.chunk_overlap = config.chunk.chunk_overlap
        self.min_chunk_size = config.chunk.min_chunk_size

    def chunk_document(self, doc: DocumentStructure) -> list[SemanticChunk]:
        """对整个文档结构进行切分"""
        chunks = []
        chunk_index = 0
        current_section = ""

        for page_info in doc.pages:
            blocks = page_info.blocks
            if not blocks:
                continue

            # 按页面内顺序处理文本块
            current_chunk_text = ""
            current_chunk_start_page = page_info.page_num
            current_block_type = "paragraph"

            for block in blocks:
                # 更新当前章节
                if block.block_type == "heading":
                    # 遇到新标题先保存当前块
                    if current_chunk_text.strip():
                        chunks.append(self._create_chunk(
                            current_chunk_text, current_chunk_start_page,
                            chunk_index, current_section, current_block_type
                        ))
                        chunk_index += 1
                    current_section = block.text
                    current_chunk_text = ""
                    current_block_type = "heading"
                    current_chunk_start_page = block.page
                    continue

                if block.block_type == "subheading":
                    if current_chunk_text.strip():
                        chunks.append(self._create_chunk(
                            current_chunk_text, current_chunk_start_page,
                            chunk_index, current_section, current_block_type
                        ))
                        chunk_index += 1
                    current_chunk_text = ""
                    current_block_type = "subheading"
                    current_chunk_start_page = block.page
                    current_chunk_text = block.text
                    continue

                block_text = block.text
                if not block_text.strip():
                    continue

                # 如果加上这个 block 会超过 chunk_size，先保存当前块
                if len(current_chunk_text) + len(block_text) > self.chunk_size and current_chunk_text:
                    chunks.append(self._create_chunk(
                        current_chunk_text, current_chunk_start_page,
                        chunk_index, current_section, current_block_type
                    ))
                    chunk_index += 1
                    # 重叠策略：保留最后 overlap 字符
                    overlap_text = current_chunk_text[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                    current_chunk_text = overlap_text + "\n" + block_text
                    current_chunk_start_page = block.page
                    current_block_type = block.block_type
                else:
                    if current_chunk_text:
                        current_chunk_text += "\n" + block_text
                    else:
                        current_chunk_text = block_text
                        current_block_type = block.block_type

            # 页面结束，保存最后的块
            if current_chunk_text.strip():
                chunks.append(self._create_chunk(
                    current_chunk_text, current_chunk_start_page,
                    chunk_index, current_section, current_block_type
                ))
                chunk_index += 1

        # 处理表格 - 每个表格作为独立块
        for page_info in doc.pages:
            for table in page_info.tables:
                table_text = f"[表格 - 第{table.page}页]\n{table.raw_text}"
                chunks.append(SemanticChunk(
                    text=table_text,
                    page=table.page,
                    chunk_index=chunk_index,
                    section_title=current_section,
                    block_type="table",
                    metadata={
                        "is_table": True,
                        "headers": table.headers,
                        "table_index": table.index_on_page,
                    }
                ))
                chunk_index += 1

        # 合并过小的块
        chunks = self._merge_small_chunks(chunks)

        logger.info(f"Created {len(chunks)} chunks from {doc.total_pages} pages")
        return chunks

    def _create_chunk(
        self, text: str, page: int, idx: int, section: str, block_type: str
    ) -> SemanticChunk:
        return SemanticChunk(
            text=text.strip(),
            page=page,
            chunk_index=idx,
            section_title=section,
            block_type=block_type,
            metadata={"char_count": len(text), "source_page": page},
        )

    def _merge_small_chunks(self, chunks: list) -> list:
        """合并过小的块到相邻块"""
        if len(chunks) < 2:
            return chunks

        merged = []
        i = 0
        while i < len(chunks):
            chunk = chunks[i]
            if len(chunk.text) < self.min_chunk_size and i > 0:
                # 合并到前一个块
                prev = merged[-1]
                prev.text += "\n" + chunk.text
                prev.metadata["merged_from"] = chunk.chunk_index
            else:
                merged.append(chunk)
            i += 1
        return merged

    def save_chunks(self, chunks: list, output_path: Optional[str] = None):
        """保存切分结果"""
        if output_path is None:
            from config import OUTPUT_DIR
            output_path = str(OUTPUT_DIR / "chunks" / "chunks.json")

        data = [c.to_dict() for c in chunks]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(chunks)} chunks to {output_path}")
        return output_path


class SimpleChunker:
    """
    简化切分器（无结构化信息时的后备方案）
    按段落自然分割，不依赖预解析的文档结构。
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str, page: int = 1) -> list[SemanticChunk]:
        """按段落分割文本"""
        paragraphs = re.split(r"\n\s*\n", text)
        chunks = []
        current = ""
        chunk_idx = 0
        start_page = page

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current) + len(para) > self.chunk_size and current:
                chunks.append(SemanticChunk(
                    text=current.strip(),
                    page=start_page,
                    chunk_index=chunk_idx,
                ))
                chunk_idx += 1
                current = para[-self.chunk_overlap:] + "\n" + para if self.chunk_overlap else para
            else:
                current = (current + "\n" + para) if current else para

        if current.strip():
            chunks.append(SemanticChunk(
                text=current.strip(),
                page=start_page,
                chunk_index=chunk_idx,
            ))

        return chunks
