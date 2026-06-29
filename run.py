#!/usr/bin/env python3
"""
企业文档解析与问答系统 - 入口脚本

用法:
    # 1. 解析文档并索引
    python run.py ingest <pdf_path>

    # 2. 交互式问答
    python run.py ask <pdf_path>

    # 3. 单次问答
    python run.py qa <pdf_path> "你的问题"

    # 4. 运行测试
    python run.py test <pdf_path>

    # 5. 启动 Streamlit Web UI
    streamlit run run.py -- web <pdf_path>

环境变量:
    OPENAI_API_KEY    OpenAI 兼容 API Key（可选，无 Key 时用 Mock 模式）
    DEEPSEEK_API_KEY  DeepSeek API Key
    OPENAI_BASE_URL   API 地址（默认: https://api.deepseek.com/v1）
"""
import sys
import argparse
from pathlib import Path

# 添加项目根路径
sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger


def ingest_pdf(pdf_path: str):
    """步骤1: 解析 PDF 并构建检索索引"""
    from config import config
    from parse.pdf_parser import PDFParser
    from chunk.text_splitter import DocumentChunker
    from vectordb.embedding import EmbeddingEngine
    from vectordb.vector_store import VectorStore
    from vectordb.hybrid_retriever import HybridRetriever

    logger.info("=" * 60)
    logger.info(f"📄 开始处理文档: {pdf_path}")
    logger.info("=" * 60)

    # ── 1. 解析 PDF ──
    logger.info("\n[1/4] 解析 PDF...")
    parser = PDFParser()
    doc = parser.parse(pdf_path)

    # 保存结构化输出
    parsed_path = config.OUTPUT_DIR / f"{Path(pdf_path).stem}_parsed.json"
    parser.save_structured_output(doc, str(parsed_path))
    logger.info(f"  → 共 {doc.total_pages} 页, {sum(len(p.tables) for p in doc.pages)} 个表格")

    # ── 2. 文档切分 ──
    logger.info("\n[2/4] 文档切分...")
    chunker = DocumentChunker()
    chunks = chunker.chunk_document(doc)

    for c in chunks[:3]:
        logger.info(f"  Chunk[{c.chunk_index}] p{c.page} | {c.block_type}: {c.text[:60]}...")
    logger.info(f"  → 共 {len(chunks)} 个语义块")

    # 保存切分结果
    chunker.save_chunks(chunks)

    # ── 3. 向量化并建索引 ──
    logger.info("\n[3/4] 向量化并构建索引...")
    embedding_engine = EmbeddingEngine()
    texts = [c.text for c in chunks]
    embeddings = embedding_engine.encode(texts)

    logger.info(f"  Embedding dim: {embeddings.shape[1]}")

    vector_store = VectorStore(dim=embeddings.shape[1])
    vector_store.add(embeddings, chunks)

    # ── 4. BM25 索引 ──
    logger.info("\n[4/4] 构建 BM25 索引...")
    retriever = HybridRetriever(vector_store, embedding_engine)
    retriever.build_bm25_index(chunks)

    # 持久化
    vector_store.save(name=Path(pdf_path).stem)
    logger.info(f"\n✅ 文档处理完成！索引已保存")

    return retriever, vector_store, embedding_engine


def interactive_qa(pdf_path: str):
    """交互式问答模式"""
    logger.info("正在加载文档索引...")
    retriever, vector_store, embedding_engine = load_or_build(pdf_path)

    from qa.answer_generator import AnswerGenerator
    from config import config

    generator = AnswerGenerator()
    mock_info = " (Mock模式)" if config.llm.use_mock else ""

    print("\n" + "=" * 60)
    print(f"📖 文档问答系统{mock_info}")
    print(f"📄 当前文档: {pdf_path}")
    print("💡 输入你的问题，或输入 'quit' 退出")
    print("=" * 60 + "\n")

    while True:
        try:
            question = input("❓ 你的问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见！")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("👋 再见！")
            break

        # 检索
        chunks = retriever.retrieve(question)

        if not chunks:
            print("\n⚠️ 未找到相关内容。\n")
            continue

        # 生成回答
        result = generator.answer(question, chunks)

        print(f"\n{'='*60}")
        print(f"📝 回答:\n{result['answer']}")
        print(f"\n📄 来源: 第{', 第'.join(str(s['page']) for s in result['sources'])}页")
        print(f"🎯 置信度: {result['confidence']} | 检索数: {result['retrieval_count']}")
        print(f"{'='*60}\n")


def single_qa(pdf_path: str, question: str):
    """单次问答"""
    retriever, vector_store, embedding_engine = load_or_build(pdf_path)

    from qa.answer_generator import AnswerGenerator
    from config import config

    generator = AnswerGenerator()
    chunks = retriever.retrieve(question)
    result = generator.answer(question, chunks)

    print(f"\n{'='*60}")
    print(f"📝 回答:\n{result['answer']}")
    if result.get("sources"):
        print(f"\n📄 来源: 第{', 第'.join(str(s['page']) for s in result['sources'])}页")
    print(f"🎯 置信度: {result['confidence']} | Mock模式: {config.llm.use_mock}")
    print(f"{'='*60}\n")

    return result


def run_tests(pdf_path: str):
    """运行测试用例"""
    retriever, vector_store, embedding_engine = load_or_build(pdf_path)

    from qa.answer_generator import AnswerGenerator
    from evaluate.evaluator import Evaluator, TEST_CASES

    logger.info("开始运行测试...")
    generator = AnswerGenerator()
    evaluator = Evaluator()
    results = evaluator.run_tests(retriever, generator)

    summary = evaluator.summary()
    print("\n" + "=" * 60)
    print("📊 测试摘要")
    print(f"  总测试: {summary['total']}")
    print(f"  通过: {summary['passed']}")
    print(f"  未通过: {summary['failed']}")
    print(f"  通过率: {summary['pass_rate']}%")
    print(f"  拒答正确: {summary.get('rejection_correct', 0)}/{summary.get('rejection_total', 0)}")
    print("=" * 60)

    # 详细结果
    for r in results:
        case = r["test_case"]
        result = r["result"]
        status = "✅" if (
            case["type"] == "rejection" and result.get("rejected")
        ) or (
            case["type"] != "rejection" and result.get("confidence", "none") != "none"
        ) else "❌"
        print(f"\n{status} [{case['id']}] {case['type']}")
        print(f"   问题: {case['question']}")
        print(f"   置信度: {result.get('confidence', 'N/A')}")
        print(f"   检索数: {result.get('retrieval_count', 0)}")

    return results


def web_ui(file_path: str):
    """
    Streamlit Web UI 入口。

    用法: streamlit run run.py -- web <pdf_path>
    """
    import streamlit as st

    st.set_page_config(
        page_title="📖 文档问答系统",
        page_icon="📖",
        layout="wide",
    )

    st.title("📖 企业文档解析与问答系统")
    st.markdown("上传 PDF，基于自然语言提问，获取带来源引用的答案")

    uploaded_file = st.file_uploader("上传 PDF", type=["pdf"])

    if uploaded_file:
        pdf_path = Path(file_path) if file_path and not file_path.startswith("--") else None

        if not pdf_path:
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                pdf_path = tmp.name

        with st.spinner("解析文档..."):
            retriever, _, _ = load_or_build(pdf_path)

        st.success("文档加载完成")

        question = st.text_input("💬 输入你的问题")
        if question:
            from qa.answer_generator import AnswerGenerator
            generator = AnswerGenerator()
            chunks = retriever.retrieve(question)
            result = generator.answer(question, chunks)

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown("### 📝 回答")
                st.markdown(result["answer"])

            with col2:
                st.markdown("### 📊 信息")
                st.metric("置信度", result.get("confidence", "N/A"))
                st.metric("检索片段", result.get("retrieval_count", 0))
                if result.get("sources"):
                    st.markdown("**来源:**")
                    for s in result["sources"]:
                        st.markdown(f"- 第{s['page']}页 ({s['section']})")

            # 展示检索到的上下文
            with st.expander("🔍 检索到的原始片段"):
                for i, item in enumerate(chunks, 1):
                    st.markdown(f"**片段 {i}** (第{item['chunk'].page}页, 得分: {item['score']:.4f})")
                    st.text_area("", item["chunk"].text, height=100, label_visibility="collapsed")


def load_or_build(pdf_path: str):
    """加载已有索引，如果没有则构建"""
    from config import config
    from vectordb.embedding import EmbeddingEngine
    from vectordb.vector_store import VectorStore
    from vectordb.hybrid_retriever import HybridRetriever

    pdf_name = Path(pdf_path).stem

    embedding_engine = EmbeddingEngine()
    vector_store = VectorStore(dim=embedding_engine.dimension)

    # 尝试加载已有索引
    if vector_store.load(name=pdf_name):
        logger.info("加载已有索引...")
        retriever = HybridRetriever(vector_store, embedding_engine)
        retriever.build_bm25_index(vector_store.chunks)
        return retriever, vector_store, embedding_engine

    # 构建新索引
    logger.info("索引不存在，开始构建...")
    return ingest_pdf(pdf_path)


def main():
    parser = argparse.ArgumentParser(
        description="企业文档解析与问答系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run.py ingest document.pdf      # 解析文档
  python run.py ask document.pdf         # 交互式问答
  python run.py qa document.pdf "问题"   # 单次问答
  python run.py test document.pdf        # 运行测试
  streamlit run run.py -- web            # Web UI
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="解析文档并构建索引")
    p_ingest.add_argument("pdf_path", help="PDF 文件路径")

    # ask
    p_ask = subparsers.add_parser("ask", help="交互式问答")
    p_ask.add_argument("pdf_path", help="PDF 文件路径")

    # qa
    p_qa = subparsers.add_parser("qa", help="单次问答")
    p_qa.add_argument("pdf_path", help="PDF 文件路径")
    p_qa.add_argument("question", help="问题")

    # test
    p_test = subparsers.add_parser("test", help="运行测试")
    p_test.add_argument("pdf_path", help="PDF 文件路径")

    # web (streamlit)
    p_web = subparsers.add_parser("web", help="Streamlit Web UI")
    p_web.add_argument("pdf_path", help="PDF 文件路径")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_pdf(args.pdf_path)
    elif args.command == "ask":
        interactive_qa(args.pdf_path)
    elif args.command == "qa":
        single_qa(args.pdf_path, args.question)
    elif args.command == "test":
        run_tests(args.pdf_path)
    elif args.command == "web":
        web_ui(args.pdf_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
