"""
LLM 调用引擎：
- OpenAI 兼容 API（DeepSeek/OpenAI 等）
- Mock 模式（无 API key 时的演示方案）
"""
import json
from pathlib import Path
from typing import Optional
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import config


class LLMEngine:
    """
    LLM 调用引擎。

    两种模式：
    - API 模式：调用 OpenAI 兼容 API（DeepSeek / OpenAI）
    - Mock 模式：基于检索结果做规则回答，用于无 API 时的演示
    """

    def __init__(self):
        self.mock_mode = config.llm.use_mock
        if self.mock_mode:
            logger.info("LLM Engine running in MOCK mode (no API key configured)")
        else:
            logger.info(f"LLM Engine: model={config.llm.model}, base_url={config.llm.base_url}")

    def chat(self, messages: list[dict], **kwargs) -> str:
        """调用 LLM"""
        if self.mock_mode:
            return self._mock_chat(messages)
        return self._api_chat(messages, **kwargs)

    def _api_chat(self, messages: list[dict], **kwargs) -> str:
        """通过 API 调用 LLM"""
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=config.llm.api_key,
                base_url=config.llm.base_url,
            )

            response = client.chat.completions.create(
                model=config.llm.model,
                messages=messages,
                temperature=kwargs.get("temperature", config.llm.temperature),
                max_tokens=kwargs.get("max_tokens", config.llm.max_tokens),
            )
            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            raise

    def _mock_chat(self, messages: list[dict]) -> str:
        """
        Mock 模式：基于检索内容生成回答。

        策略：
        1. 提取用户问题和检索到的上下文
        2. 如果上下文足够，用模板规则生成回答
        3. 如果上下文不足，返回拒答
        """
        # 提取最后一条用户消息
        user_msg = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_msg = m.get("content", "")
                break

        # 从系统消息中提取上下文
        context = ""
        for m in messages:
            if m.get("role") == "system":
                content = m.get("content", "")
                if "上下文" in content or "context" in content.lower():
                    context = content
                    break

        if not context.strip():
            return self._make_no_answer(
                "未能找到相关文档内容。请确认文档已正确加载。"
            )

        # 简单的规则回答
        return self._rule_based_answer(user_msg, context)

    def _rule_based_answer(self, query: str, context: str) -> str:
        """基于规则的 mock 回答"""
        # 提取上下文中的关键句子
        lines = [l.strip() for l in context.split("\n") if l.strip()]
        relevant_lines = lines[:5]  # 最多取前5行

        # 构造引用信息
        page_refs = []
        for line in lines:
            if "第" in line and "页" in line:
                page_refs.append(line)

        source_info = ""
        if page_refs:
            source_info = f"\n\n📄 来源：\n" + "\n".join(f"  - {r}" for r in page_refs[:3])

        # 生成回答
        answer_parts = [
            f"**问题：{query}**\n",
            "**回答（Mock模式）：**\n",
            f"根据文档内容，相关内容如下：\n",
            "\n".join(f"> {line}" for line in relevant_lines),
            source_info,
            "\n---",
            "_⚠️ 当前为 Mock 模式（未配置 LLM API Key）。回答基于检索到的原文片段。配置 API Key 后可获得更准确的回答。_\n",
            "**建议配置：** 设置环境变量 `OPENAI_API_KEY` 或 `DEEPSEEK_API_KEY`",
        ]

        return "\n".join(part for part in answer_parts if part)

    def _make_no_answer(self, reason: str) -> str:
        """生成拒答"""
        return (
            f"⚠️ **无法回答**\n\n"
            f"{reason}\n\n"
            "**可能原因：**\n"
            "- 问题与文档内容不相关\n"
            "- 检索到的内容不足以支撑答案\n"
            "- 文档解析不完整\n\n"
            "**建议：** 请尝试改写问题，或检查原始文档。"
        )
