"""
答案生成器：整合检索和 LLM，输出最终答案
"""
import json
import re
from pathlib import Path
from typing import Optional
from datetime import datetime
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import config
from qa.llm_engine import LLMEngine
from qa.prompt_templates import build_qa_messages, build_extract_messages


class AnswerGenerator:
    """
    答案生成器。

    流程：
    1. 接收问题 + 检索结果
    2. 构建 prompt
    3. 调用 LLM 生成答案
    4. 后处理：提取引用、置信度评估
    """

    def __init__(self, llm_engine: Optional[LLMEngine] = None):
        self.llm = llm_engine or LLMEngine()

    def answer(
        self,
        question: str,
        chunks: list[dict],
        mode: str = "qa",
    ) -> dict:
        """
        生成回答。

        Args:
            question: 用户问题
            chunks: 检索到的相关块 [{"chunk": SemanticChunk, "score": float}]
            mode: "qa" 或 "extract"

        Returns:
            {"question": ..., "answer": ..., "sources": [...], "mode": ..., "timestamp": ...}
        """
        if not chunks:
            return self._no_answer(question, "检索未找到相关内容")

        # 构建消息并调用 LLM
        if mode == "extract":
            messages = build_extract_messages(["key_info"], chunks)
        else:
            messages = build_qa_messages(question, chunks)

        try:
            raw_answer = self.llm.chat(messages)
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return self._no_answer(question, f"LLM 调用异常: {str(e)}")

        # 后处理
        sources = self._extract_source_info(chunks)
        confidence = self._estimate_confidence(chunks)

        result = {
            "question": question,
            "answer": raw_answer,
            "sources": sources,
            "confidence": confidence,
            "mode": mode,
            "mock_mode": self.llm.mock_mode,
            "timestamp": datetime.now().isoformat(),
            "retrieval_count": len(chunks),
            "top_score": round(chunks[0]["score"], 4) if chunks else 0,
        }

        return result

    def answer_with_rejection(
        self, question: str, chunks: list[dict], threshold: Optional[float] = None
    ) -> dict:
        """
        带拒答机制的问答。

        当检索分数低于阈值时，直接拒答而非强行回答。
        """
        threshold = threshold or config.vectordb.similarity_threshold

        if not chunks:
            return self._no_answer(question, "未找到相关文档内容，无法回答此问题。")

        if chunks[0]["score"] < threshold:
            return self._no_answer(
                question,
                f"检索相关度 ({chunks[0]['score']:.2f}) 低于阈值 ({threshold})，证据不足。",
            )

        return self.answer(question, chunks)

    def _extract_source_info(self, chunks: list[dict]) -> list[dict]:
        """提取来源信息"""
        sources = []
        seen_pages = set()
        for item in chunks:
            chunk = item["chunk"]
            page = chunk.page
            if page not in seen_pages:
                sources.append({
                    "page": page,
                    "section": chunk.section_title,
                    "score": round(item.get("score", 0), 4),
                    "preview": chunk.text[:150] + "...",
                })
                seen_pages.add(page)
        return sources

    def _estimate_confidence(self, chunks: list[dict]) -> str:
        """
        估算置信度（简化版）

        规则：
        - top_score > 0.8 → high
        - top_score > 0.5 → medium
        - 否则 → low
        """
        if not chunks:
            return "none"
        top = chunks[0]["score"]
        if top > 0.8:
            return "high"
        elif top > 0.5:
            return "medium"
        return "low"

    def _no_answer(self, question: str, reason: str) -> dict:
        """生成拒答结果"""
        return {
            "question": question,
            "answer": f"⚠️ 无法回答：{reason}",
            "sources": [],
            "confidence": "none",
            "mode": "qa",
            "mock_mode": self.llm.mock_mode,
            "timestamp": datetime.now().isoformat(),
            "retrieval_count": 0,
            "top_score": 0,
            "rejected": True,
            "rejection_reason": reason,
        }

    def save_result(self, result: dict, output_dir: Optional[str] = None):
        """保存问答结果"""
        if output_dir is None:
            from config import OUTPUT_DIR
            output_dir = str(OUTPUT_DIR / "qa_results")

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # 文件名：时间戳 + 问题摘要
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_q = re.sub(r'\W+', '_', result["question"])[:40]
        filename = f"{ts}_{safe_q}.json"
        filepath = Path(output_dir) / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info(f"Result saved: {filepath}")
        return str(filepath)
