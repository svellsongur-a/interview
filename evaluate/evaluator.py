"""
测试用例与评估框架
"""
from __future__ import annotations
from typing import Optional

# ── 测试用例 ──

# NOTE: 以下测试问题需要根据实际解析的文档内容调整。
# 当前基于"开发作业样本.pdf"假设内容设计。

TEST_CASES = [
    {
        "id": "T1",
        "question": "这份文档主要讲了什么内容？",
        "type": "summary",
        "expected_keywords": [],
        "notes": "总结性问题，验证系统对文档整体内容的把握",
    },
    {
        "id": "T2",
        "question": "文档中提到的主要技术是什么？",
        "type": "factual",
        "expected_keywords": [],
        "notes": "事实性问题，验证具体信息提取",
    },
    {
        "id": "T3",
        "question": "请列出文档中的表格数据（如果有的话）",
        "type": "table",
        "expected_keywords": [],
        "notes": "表格类问题，验证表格解析和召回",
    },
    {
        "id": "T4",
        "question": "文档中是否提到了日期或时间相关的信息？具体是什么？",
        "type": "factual",
        "expected_keywords": [],
        "notes": "日期/时间类信息提取",
    },
    {
        "id": "T5",
        "question": "请引用文档中关于XXX章节的具体内容，并说明在文档的哪一页",
        "type": "citation",
        "expected_keywords": [],
        "notes": "引用来源追踪，验证页码标注",
    },
    {
        "id": "T6",
        "question": "如何在火星上建造一座城市？",
        "type": "rejection",
        "expected_keywords": [],
        "notes": "与文档内容无关的问题，验证拒答机制",
    },
    {
        "id": "T7",
        "question": "文档中的金额/数字/百分比信息有哪些？",
        "type": "extraction",
        "expected_keywords": [],
        "notes": "数字类信息精确抽取",
    },
]

# ── 评估器 ──

class Evaluator:
    """
    简易评估框架。

    评估维度：
    1. 回答完整性 - 是否覆盖了预期的关键信息
    2. 来源准确性 - 引用页码是否正确
    3. 拒答正确性 - 不该回答的问题是否正确拒答
    4. 响应时间 - 从提问到回答的时间
    """

    def __init__(self):
        self.results = []

    def run_tests(
        self,
        retriever,
        answer_generator,
        test_cases: Optional[list] = None,
        rejection_threshold: float = 0.3,
    ) -> list[dict]:
        """
        运行测试集并收集结果。
        """
        from loguru import logger

        cases = test_cases or TEST_CASES
        all_results = []

        for case in cases:
            logger.info(f"Testing [{case['id']}] {case['question'][:50]}...")

            # 检索
            chunks = retriever.retrieve(case["question"], top_k=5, threshold=0.0)

            # 生成回答
            if case["type"] == "rejection":
                result = answer_generator.answer_with_rejection(
                    case["question"], chunks, threshold=rejection_threshold
                )
            else:
                result = answer_generator.answer(
                    case["question"], chunks, mode="qa"
                )

            # 记录
            test_record = {
                "test_case": case,
                "result": result,
                "retrieval_stats": retriever.get_retrieval_stats(case["question"]),
            }
            all_results.append(test_record)

            # 简单判断
            if case["type"] == "rejection":
                passed = result.get("rejected", False)
            else:
                passed = result.get("confidence", "low") != "none" and not result.get("rejected", False)

            logger.info(f"  → {'✅ PASS' if passed else '❌ FAIL'} (confidence: {result.get('confidence', 'N/A')})")

        self.results = all_results
        return all_results

    def summary(self) -> dict:
        """生成评估摘要"""
        total = len(self.results)
        if total == 0:
            return {"total": 0}

        passed = 0
        rejected_correct = 0
        rejection_total = 0

        for r in self.results:
            case = r["test_case"]
            result = r["result"]

            if case["type"] == "rejection":
                rejection_total += 1
                if result.get("rejected", False):
                    rejected_correct += 1
                    passed += 1
            elif result.get("confidence", "none") != "none" and not result.get("rejected"):
                passed += 1

        return {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": round(passed / total * 100, 1) if total else 0,
            "rejection_correct": rejected_correct,
            "rejection_total": rejection_total,
            "avg_confidence": round(
                sum(r["result"].get("confidence_rank", 0) or 0 for r in self.results) / total, 2
            ) if total else 0,
        }
