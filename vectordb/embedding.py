"""
Embedding 模型封装
支持 sentence-transformers 本地模型，也可扩展 API 调用
"""
import numpy as np
from typing import Optional
from pathlib import Path
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import config


class EmbeddingEngine:
    """
    Embedding 引擎。

    当前使用 sentence-transformers 本地模型：
    - text2vec-base-chinese: 专门针对中文优化，轻量级，CPU 可用
    - BGE-small-zh: 备选方案，效果略好

    优点：无需 API key，离线可用，适合演示
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or config.embedding.model_name
        self.device = config.embedding.device
        self._model = None
        logger.info(f"Embedding engine init: model={self.model_name}, device={self.device}")

    @property
    def model(self):
        """懒加载模型"""
        if self._model is None:
            try:
                import os
                # 使用国内镜像加速（如果配置了）
                hf_endpoint = config.embedding.hf_endpoint
                if hf_endpoint:
                    os.environ.setdefault("HF_ENDPOINT", hf_endpoint)

                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )
                logger.info(f"Model loaded. Dim={self._model.get_sentence_embedding_dimension()}")
            except Exception as e:
                logger.error(f"Failed to load embedding model: {e}")
                raise
        return self._model

    @property
    def dimension(self) -> int:
        """获取 embedding 维度"""
        return self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """
        编码文本列表为向量。

        Args:
            texts: 文本列表
            show_progress: 是否显示进度条

        Returns:
            numpy 数组，shape=(n, dim)
        """
        if not texts:
            return np.array([])

        batch_size = config.embedding.batch_size
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2 归一化，配合余弦相似度
        )
        return np.array(embeddings)

    def encode_single(self, text: str) -> np.ndarray:
        """编码单条文本"""
        return self.encode([text], show_progress=False)[0]

    def test_embedding(self):
        """简单自检"""
        test_texts = ["这是一段测试文本", "人工智能正在改变世界"]
        vecs = self.encode(test_texts)
        sim = np.dot(vecs[0], vecs[1])
        logger.info(f"Embedding self-test: sim={sim:.4f}")
        return sim
