"""
Prompt 模板：用于文档问答和信息抽取
"""
from datetime import datetime

# ── 基础问答 Prompt ──

QA_SYSTEM_PROMPT = """你是一个专业的企业文档问答助手。你的任务是基于提供的文档上下文，准确回答用户的问题。

## 规则
1. **仅基于上下文回答**：只能使用下面给出的文档片段来回答问题。如果上下文中没有相关信息，请明确说"根据现有文档内容无法回答"。
2. **引用来源**：每个回答必须引用具体的来源页码或片段编号。
3. **诚实**：不确定的信息请标注"推测"或"可能"，不要编造。
4. **精确**：对于数字、日期、金额、比例等信息，请原样引用，不要估算。
5. **结构化**：复杂问题请用分点列表回答。

## 上下文来源
{context}

## 当前日期
{date}
"""

QA_USER_PROMPT = """## 用户问题
{question}

请基于上述上下文回答。回答格式要求：
1. 先给出核心答案
2. 引用相关来源（页码/片段）
3. 如果无法回答，说明原因"""


# ── 信息抽取 Prompt ──

EXTRACT_SYSTEM_PROMPT = """你是一个精准的信息抽取助手。请从给定的文档上下文中抽取用户指定的信息。

## 规则
1. 只抽取上下文中明确存在的信息
2. 保持原文格式（数字不四舍五入，日期不转换格式）
3. 用 JSON 格式返回结果
4. 字段值缺失时填 null

## 上下文
{context}
"""

EXTRACT_USER_PROMPT = """请从上下文抽取以下信息：
{fields}

以 JSON 格式返回，每条信息附带来源页码。"""


# ── 总结 Prompt ──

SUMMARY_PROMPT = """请对以下文档内容进行总结：

{context}

## 要求
- 保留关键数据（数字、日期、金额）
- 按原文结构组织
- 控制在 300 字以内
- 标注信息来源页码"""


def build_qa_context(chunks: list[dict]) -> str:
    """构造 QA 上下文"""
    parts = []
    for i, item in enumerate(chunks, 1):
        chunk = item["chunk"]
        score = item.get("score", 0)
        parts.append(
            f"[片段{i}] 页码: 第{chunk.page}页 | 章节: {chunk.section_title} | 相关度: {score:.2f}\n"
            f"{chunk.text}\n"
        )
    return "\n---\n".join(parts)


def build_qa_messages(question: str, context_chunks: list[dict]) -> list[dict]:
    """构建问答消息列表"""
    context = build_qa_context(context_chunks)
    context = context or "（无相关上下文）"

    system_content = QA_SYSTEM_PROMPT.format(
        context=context,
        date=datetime.now().strftime("%Y-%m-%d"),
    )

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": QA_USER_PROMPT.format(question=question)},
    ]


def build_extract_messages(fields: list[str], context_chunks: list[dict]) -> list[dict]:
    """构建信息抽取消息列表"""
    context = build_qa_context(context_chunks)
    return [
        {"role": "system", "content": EXTRACT_SYSTEM_PROMPT.format(context=context)},
        {"role": "user", "content": EXTRACT_USER_PROMPT.format(fields=", ".join(fields))},
    ]
