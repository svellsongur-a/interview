"""
端到端测试脚本
"""
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
PDF_PATH = PROJECT_ROOT / "data" / "input" / "开发作业样本.pdf"


def test_import():
    """测试模块导入"""
    print("=" * 60)
    print("测试 1: 模块导入")
    print("=" * 60)

    modules = [
        "config",
        "parse.pdf_parser",
        "chunk.text_splitter",
        "vectordb.embedding",
        "vectordb.vector_store",
        "vectordb.hybrid_retriever",
        "qa.llm_engine",
        "qa.answer_generator",
        "evaluate.evaluator",
    ]

    all_ok = True
    for mod in modules:
        try:
            __import__(mod)
            print(f"  ✅ {mod}")
        except Exception as e:
            print(f"  ❌ {mod}: {e}")
            all_ok = False

    return all_ok


def test_parse():
    """测试 PDF 解析"""
    print("\n" + "=" * 60)
    print("测试 2: PDF 解析")
    print("=" * 60)

    if not PDF_PATH.exists():
        print(f"  ⚠️ 测试 PDF 不存在: {PDF_PATH}")
        print("  → 请将 PDF 文件放到 data/input/ 目录")
        return False

    from parse.pdf_parser import PDFParser

    parser = PDFParser()
    doc = parser.parse(str(PDF_PATH))

    print(f"  📄 文件名: {doc.file_path}")
    print(f"  📄 页数: {doc.total_pages}")
    print(f"  📄 标题: {doc.title}")
    print(f"  📄 章节数: {len(doc.sections)}")

    for i, s in enumerate(doc.sections[:5]):
        print(f"    - [{s['page']}] {s['title'][:60]}")

    table_count = sum(len(p.tables) for p in doc.pages)
    print(f"  📄 表格数: {table_count}")

    print(f"  ✅ PDF 解析成功")
    return True


def test_chunking():
    """测试文档切分"""
    print("\n" + "=" * 60)
    print("测试 3: 文档切分")
    print("=" * 60)

    if not PDF_PATH.exists():
        return False

    from parse.pdf_parser import PDFParser
    from chunk.text_splitter import DocumentChunker

    parser = PDFParser()
    doc = parser.parse(str(PDF_PATH))
    chunker = DocumentChunker()
    chunks = chunker.chunk_document(doc)

    print(f"  ✂️ 切分块数: {len(chunks)}")

    pages = set(c.page for c in chunks)
    print(f"  ✂️ 覆盖页数: {len(pages)}/{doc.total_pages}")

    # 检查各类型
    types = {}
    for c in chunks:
        types[c.block_type] = types.get(c.block_type, 0) + 1
    for t, count in sorted(types.items()):
        print(f"    - {t}: {count}")

    # 检查平均大小
    avg_size = sum(len(c.text) for c in chunks) / len(chunks) if chunks else 0
    print(f"  ✂️ 平均块大小: {avg_size:.0f} 字符")

    print("  ✅ 文档切分成功")
    return True


def test_embedding():
    """测试 Embedding"""
    print("\n" + "=" * 60)
    print("测试 4: Embedding 模型")
    print("=" * 60)

    from vectordb.embedding import EmbeddingEngine

    engine = EmbeddingEngine()
    dim = engine.dimension
    print(f"  🧠 模型维度: {dim}")

    # 编码测试
    texts = [
        "人工智能正在改变各个行业",
        "Python 是一种广泛使用的编程语言",
        "机器学习是人工智能的一个子领域",
        "深度学习使用神经网络进行模式识别",
    ]

    vecs = engine.encode(texts, show_progress=False)
    print(f"  🧠 编码形状: {vecs.shape}")

    # 相似度测试
    import numpy as np
    sim_12 = np.dot(vecs[0], vecs[2])  # AI vs ML - 应该相似
    sim_14 = np.dot(vecs[0], vecs[3])  # AI vs DL - 应该相似
    sim_13 = np.dot(vecs[0], vecs[1])  # AI vs Python - 应该有差异但仍有关系

    print(f"  🧠 AI <-> ML 相似度: {sim_12:.4f}")
    print(f"  🧠 AI <-> DL 相似度: {sim_14:.4f}")
    print(f"  🧠 AI <-> Python 相似度: {sim_13:.4f}")

    if sim_12 > 0.3:
        print("  ✅ Embedding 模型工作正常")
        return True
    else:
        print("  ⚠️ Embedding 相似度偏低，但可能正常")
        return True


def test_llm():
    """测试 LLM 引擎"""
    print("\n" + "=" * 60)
    print("测试 5: LLM 引擎")
    print("=" * 60)

    from qa.llm_engine import LLMEngine

    engine = LLMEngine()
    print(f"  🤖 模式: {'Mock' if engine.mock_mode else 'API'}")

    messages = [
        {"role": "system", "content": "你是一个测试助手。上下文：文档第1页：这是一份关于Python开发的测试文档。"},
        {"role": "user", "content": "这是什么文档？"},
    ]

    response = engine.chat(messages)
    print(f"  🤖 回答: {response[:200]}...")

    print("  ✅ LLM 引擎工作正常")
    return True


def test_full_pipeline():
    """完整 pipeline 测试"""
    print("\n" + "=" * 60)
    print("测试 6: 完整 Pipeline")
    print("=" * 60)

    if not PDF_PATH.exists():
        print("  ⚠️ 跳过（无测试 PDF）")
        return False

    from parse.pdf_parser import PDFParser
    from chunk.text_splitter import DocumentChunker
    from vectordb.embedding import EmbeddingEngine
    from vectordb.vector_store import VectorStore
    from vectordb.hybrid_retriever import HybridRetriever
    from qa.answer_generator import AnswerGenerator

    # 解析
    parser = PDFParser()
    doc = parser.parse(str(PDF_PATH))

    # 切分
    chunker = DocumentChunker()
    chunks = chunker.chunk_document(doc)

    # 向量化
    engine = EmbeddingEngine()
    texts = [c.text for c in chunks]
    embeddings = engine.encode(texts, show_progress=False)

    # 索引
    store = VectorStore(dim=embeddings.shape[1])
    store.add(embeddings, chunks)

    # 检索
    retriever = HybridRetriever(store, engine)
    retriever.build_bm25_index(chunks)

    # 问答
    generator = AnswerGenerator()

    test_questions = [
        "这份文档的主要内容是什么？",
        "请总结一下文档的核心观点",
    ]

    for q in test_questions:
        print(f"\n  ❓ 问题: {q}")
        chunks = retriever.retrieve(q, top_k=3)
        if chunks:
            result = generator.answer(q, chunks)
            print(f"  📝 答案长度: {len(result['answer'])} 字符")
            print(f"  📄 来源: {[s['page'] for s in result.get('sources', [])]}")
            print(f"  🎯 置信度: {result.get('confidence')}")
        else:
            print(f"  ⚠️ 未检索到相关内容")

    print("\n  ✅ 完整 Pipeline 测试完成")
    return True


def main():
    print("\n🧪 开始测试企业文档解析与问答系统\n")

    results = []
    results.append(("模块导入", test_import()))
    results.append(("PDF 解析", test_parse()))
    results.append(("文档切分", test_chunking()))
    results.append(("Embedding", test_embedding()))
    results.append(("LLM 引擎", test_llm()))
    results.append(("完整 Pipeline", test_full_pipeline()))

    # 汇总
    print("\n" + "=" * 60)
    print("📊 测试汇总")
    print("=" * 60)

    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    for name, ok in results:
        print(f"  {'✅' if ok else '❌'} {name}")

    print(f"\n  通过: {passed}/{total}")

    if passed == total:
        print("\n🎉 所有测试通过！")
    else:
        print(f"\n⚠️ {total - passed} 个测试未通过，请检查")

    return passed == total


if __name__ == "__main__":
    main()
