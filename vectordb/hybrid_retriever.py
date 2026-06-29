"""
混合检索器：BM25 关键词检索 + FAISS 向量检索 + Rerank
"""
import numpy as np
from pathlib import Path
from typing import Optional
from loguru import logger

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    logger.warning("rank_bm25 not installed. Hybrid search degraded.")

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import config
from chunk.text_splitter import SemanticChunk
from vectordb.vector_store import VectorStore
from vectordb.embedding import EmbeddingEngine


class HybridRetriever:
    """
    混合检索器：BM25（关键词） + FAISS（语义） + 加权融合。

    策略：
    1. 同时进行 BM25 和向量检索
    2. 归一化分数后做加权融合
    3. 去重后按融合分数排序
    4. 支持相似度阈值过滤（低分拒答）
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_engine: EmbeddingEngine,
        bm25_weight: float = 0.3,
        vector_weight: float = 0.7,
    ):
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.bm25: Optional[BM25Okapi] = None
        self._chunks_for_bm25: list = []

    def build_bm25_index(self, chunks: list[SemanticChunk]):
        """构建 BM25 索引"""
        if not BM25_AVAILABLE:
            logger.warning("BM25 not available, skipping")
            return

        # 分词：简单按字符 n-gram + 空格分割（中文友好）
        tokenized = [self._tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        self._chunks_for_bm25 = chunks
        logger.info(f"BM25 index built: {len(chunks)} documents")

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """
        简单分词（无需 jieba 等重依赖）。
        字符级别的 bigram 对中文有效。
        """
        # 基础：按空格/标点分
        tokens = []
        for word in text.replace("\n", " ").split():
            word = word.strip("，。！？,.!?").strip()
            if word:
                tokens.append(word)
                # 对中文词额外做 bigram
                if any('\u4e00' <= c <= '\u9fff' for c in word):
                    for i in range(len(word) - 1):
                        tokens.append(word[i:i+2])
        return tokens

    def retrieve(
        self, query: str, top_k: int = 5, threshold: Optional[float] = None
    ) -> list[dict]:
        """执行混合检索"""

        threshold = threshold or config.vectordb.similarity_threshold

        # 1. 向量检索
        query_vec = self.embedding_engine.encode_single(query)
        vec_results = self.vector_store.search(query_vec, top_k=max(top_k * 2, 10), threshold=0.0)

        # 归一化向量分数
        vec_scores = {r["chunk"].chunk_index: r["score"] for r in vec_results}
        max_vec = max(vec_scores.values()) if vec_scores else 1.0
        if max_vec > 0:
            vec_scores = {k: v / max_vec for k, v in vec_scores.items()}

        # 2. BM25 关键词检索
        bm25_scores = {}
        if self.bm25 and BM25_AVAILABLE:
            tokenized_query = self._tokenize(query)
            bm25_raw = self.bm25.get_scores(tokenized_query)
            max_bm25 = max(bm25_raw) if any(bm25_raw) else 1.0
            for i, score in enumerate(bm25_raw):
                if score > 0 and i < len(self._chunks_for_bm25):
                    chunk = self._chunks_for_bm25[i]
                    bm25_scores[chunk.chunk_index] = score / max_bm25

        # 3. 加权融合
        fused = {}
        all_indices = set(vec_scores.keys()) | set(bm25_scores.keys())

        for idx in all_indices:
            v_score = vec_scores.get(idx, 0)
            b_score = bm25_scores.get(idx, 0)
            fused[idx] = self.vector_weight * v_score + self.bm25_weight * b_score

        # 4. 排序和阈值过滤
        sorted_indices = sorted(fused, key=fused.get, reverse=True)

        results = []
        for idx in sorted_indices[:top_k]:
            score = fused[idx]
            if score >= threshold:
                chunk = self._find_chunk(idx)
                if chunk:
                    results.append({
                        "chunk": chunk,
                        "score": score,
                        "source_type": "hybrid",
                    })

        # 5. 按原始页码排序，提供更好的上下文
        results.sort(key=lambda r: (r["chunk"].page, r["chunk"].chunk_index))

        return results

    def _find_chunk(self, chunk_index: int) -> Optional[SemanticChunk]:
        """根据 chunk_index 找到对应的 chunk"""
        for c in self.vector_store.chunks:
            if c.chunk_index == chunk_index:
                return c
        for c in self._chunks_for_bm25:
            if c.chunk_index == chunk_index:
                return c
        return None

    def get_retrieval_stats(self, query: str) -> dict:
        """获取检索统计（用于调试和效果分析）"""
        results = self.retrieve(query, top_k=10)
        if not results:
            return {
                "query": query,
                "total_hits": 0,
                "max_score": 0,
                "avg_score": 0,
                "top_pages": [],
            }

        scores = [r["score"] for r in results]
        pages = list(set(r["chunk"].page for r in results))
        return {
            "query": query,
            "total_hits": len(results),
            "max_score": round(max(scores), 4),
            "avg_score": round(sum(scores) / len(scores), 4),
            "top_pages": sorted(pages),
        }
