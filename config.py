"""
配置中心：所有系统参数统一管理
"""
import os
from pathlib import Path
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# ── 项目路径 ──
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"

# 确保关键目录存在
for d in [INPUT_DIR, OUTPUT_DIR, OUTPUT_DIR / "chunks", OUTPUT_DIR / "vectordb", OUTPUT_DIR / "qa_results"]:
    d.mkdir(parents=True, exist_ok=True)


class ChunkConfig(BaseModel):
    """文档切分配置"""
    chunk_size: int = Field(default=1000, description="每个文本块的最大字符数")
    chunk_overlap: int = Field(default=200, description="块之间的重叠字符数")
    min_chunk_size: int = Field(default=100, description="最小块大小，低于此值的块会被合并或丢弃")
    headers_to_split_on: list = Field(
        default=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        description="用来判断章节层级的标题标记"
    )


class EmbeddingConfig(BaseModel):
    """Embedding 模型配置"""
    model_name: str = Field(
        default="shibing624/text2vec-base-chinese",
        description="sentence-transformers 模型名"
    )
    # 国内用户建议用 HF Mirror 下载模型: https://hf-mirror.com
    hf_endpoint: str = Field(
        default="https://hf-mirror.com",
        description="HuggingFace 镜像地址（国内加速）"
    )
    device: str = Field(default="cpu", description="'cpu' or 'cuda'")
    batch_size: int = Field(default=32)


class VectorDBConfig(BaseModel):
    """向量库配置"""
    index_dir: str = Field(
        default=str(OUTPUT_DIR / "vectordb"),
        description="FAISS 索引持久化目录"
    )
    top_k: int = Field(default=5, description="向量检索返回数量")
    similarity_threshold: float = Field(
        default=0.3, description="相似度阈值，低于此值认为无相关结果"
    )


class LLMConfig(BaseModel):
    """LLM 配置"""
    engine: str = Field(default="openai", description="'openai' or 'mock'")
    model: str = Field(default="deepseek-chat", description="模型名")
    base_url: str = Field(
        default=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
        description="API 地址"
    )
    api_key: str = Field(
        default=os.getenv("OPENAI_API_KEY", os.getenv("DEEPSEEK_API_KEY", "")),
        description="API Key"
    )
    temperature: float = Field(default=0.1)
    max_tokens: int = Field(default=2048)
    # Mock 模式用于无 API 时的演示
    use_mock: bool = Field(
        default=False,
        description="无 API Key 时自动切换 mock"
    )

    def model_post_init(self, __context):
        if not self.api_key or self.api_key.strip() == "":
            self.use_mock = True


class SystemConfig(BaseModel):
    """系统总配置"""
    chunk: ChunkConfig = Field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vectordb: VectorDBConfig = Field(default_factory=VectorDBConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    debug: bool = Field(default=False, description="调试模式，保留所有中间结果")


config = SystemConfig()
