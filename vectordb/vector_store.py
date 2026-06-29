"""
FAISS 向量存储：索引管理和相似度检索
"""
import os
import json
import numpy as np
from pathlib import Path
from typing import Optional
from loguru import logger

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss-cpu not installed. Vector search disabled.")

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import config
from chunk.text_splitter import SemanticChunk


class VectorStore:
    """
    基于 FAISS 的向量存储。

    功能：
    - 批量添加文档向量
    - 基于余弦相似度的 top-k 检索
    - 索引持久化
    """

    def __init__(self, dim: int, index_dir: Optional[str] = None):
        if not FAISS_AVAILABLE:
            raise ImportError("faiss-cpu required. Install: pip install faiss-cpu")

        self.dim = dim
        self.index_dir = Path(index_dir or config.vectordb.index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        # 使用 IndexFlatIP (内积) 配合 L2 归一化向量 = 余弦相似度
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[SemanticChunk] = []

        logger.info(f"VectorStore initialized: dim={dim}, index_dir={self.index_dir}")

    def add(self, embeddings: np.ndarray, chunks: list[SemanticChunk]):
        """添加向量和对应的文本块"""
        if embeddings.shape[1] != self.dim:
            raise ValueError(
                f"Embedding dim mismatch: got {embeddings.shape[1]}, expected {self.dim}"
            )

        self.index.add(embeddings.astype(np.float32))
        self.chunks.extend(chunks)
        logger.info(f"Added {len(chunks)} vectors. Total: {self.index.ntotal}")

    def search(
        self,
        query_vec: np.ndarray,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> list[dict]:
        """
        检索最相似的文本块。

        Returns:
            list[dict]: [{"chunk": SemanticChunk, "score": float}, ...]
        """
        if self.index.ntotal == 0:
            return []

        top_k = top_k or config.vectordb.top_k
        threshold = threshold or config.vectordb.similarity_threshold

        query_vec = query_vec.reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(query_vec, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS 空结果
                continue
            if score >= threshold:
                results.append({
                    "chunk": self.chunks[idx],
                    "score": float(score),
                })

        return results

    def search_multi(self, query_vec: np.ndarray, **kwargs) -> list[dict]:
        """search 的别名，兼容性接口"""
        return self.search(query_vec, **kwargs)

    def save(self, name: str = "default"):
        """持久化索引"""
        if self.index.ntotal == 0:
            logger.warning("No vectors to save")
            return

        index_path = self.index_dir / f"index_{name}.faiss"
        chunks_path = self.index_dir / f"chunks_{name}.json"

        faiss.write_index(self.index, str(index_path))

        chunks_data = [c.to_dict() for c in self.chunks]
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved index ({self.index.ntotal} vectors) and chunks to {self.index_dir}")

    def load(self, name: str = "default"):
        """加载已持久化的索引"""
        index_path = self.index_dir / f"index_{name}.faiss"
        chunks_path = self.index_dir / f"chunks_{name}.json"

        if not index_path.exists() or not chunks_path.exists():
            logger.warning(f"Index files not found: {index_path}")
            return False

        self.index = faiss.read_index(str(index_path))
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)

        self.chunks = [
            SemanticChunk(
                text=c["text"],
                page=c["page"],
                chunk_index=c["chunk_index"],
                section_title=c.get("section_title", ""),
                block_type=c.get("block_type", "paragraph"),
                metadata=c.get("metadata", {}),
            )
            for c in chunks_data
        ]

        logger.info(f"Loaded index: {self.index.ntotal} vectors, {len(self.chunks)} chunks")
        return True

    def clear(self):
        """清空索引"""
        self.index.reset()
        self.chunks = []
        logger.info("VectorStore cleared")
