# ---------- Retriever.py ----------
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from openai import OpenAI
from OriginalChunk import read_docx, semantic_chunk


class DocumentRetriever:
    """
    文档检索器（封装了切块、向量化、检索全流程）
    """

    # ----- 1. 构造函数（Java 中的 public 类名） -----
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        """
        但 Python 没有重载，只有一个 __init__。
        """
        # 注意：这里不急着加载模型，等用的时候再加载（懒加载）
        self.model_name = model_name
        self.model = None  # 一开始是 None

        # 存放文档数据的“仓库”
        self.chunks: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.is_indexed = False  # 标记是否已经加载了文档

    # ----- 2. 私有方法（Java 中的 private） -----
    def _load_model(self):
        """
        约定：以下划线开头，表示“内部使用，外部别调”。
        """
        if self.model is None:
            # 惰性加载配置
            from sentence_transformers import SentenceTransformer

            print("加载 Embedding 模型...")
            self.model = SentenceTransformer(self.model_name)

    # ----- 3. 公共方法：加载文档 -----
    def index_document(self, docx_path: Path) -> None:
        """
        把 Word 文档吃进去，切块 + 向量化，存进对象里。
        """
        # 步骤1：读文档 + 切块（直接调用你第一个 .py 里的函数）
        print(f"读取文档: {docx_path.name}")
        full_text = read_docx(str(docx_path))  # 来自 OriginalChunk
        self.chunks = semantic_chunk(full_text)  # 来自 OriginalChunk

        if not self.chunks:
            raise ValueError("文档切块为空！")
        print(f"切分为 {len(self.chunks)} 个片段")

        # 做embedding。
        self._load_model()  # 确保模型加载了
        print("正在向量化...")
        self.embeddings = self.model.encode(self.chunks, normalize_embeddings=True)
        print(f"向量矩阵形状: {self.embeddings.shape}")
        self.is_indexed = True

    # ----- 4. 公共方法：检索（核心） -----
    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        """
        输入问题，返回 Top-K 相关片段。
        """
        if not self.is_indexed:
            raise RuntimeError("请先调用 index_document() 加载文档！")

        # 把问题转成向量
        self._load_model()
        query_vec = self.model.encode([query], normalize_embeddings=True)

        # 计算点积（相似度）
        scores = np.dot(self.embeddings, query_vec.T).flatten()

        # 取 Top-K，-1表示最后一个元素
        top_indices = np.argsort(scores)[::-1][:top_k]

        # 组装结果（直接返回元组列表，类似 Java 的 DTO）
        results = []
        for idx in top_indices:
            results.append((int(idx), float(scores[idx]), self.chunks[idx]))
        return results

    # ----- 5. 可选：添加文档的方法（支持增量） -----
    def add_documents(self, new_chunks: List[str]):
        """
        后续如果想加新文档（不用重新加载全部），可以调用这个。
        """
        if not self.is_indexed:
            self.chunks = new_chunks
        else:
            self.chunks.extend(new_chunks)

        self._load_model()
        new_embeddings = self.model.encode(new_chunks, normalize_embeddings=True)

        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

        self.is_indexed = True
        print(f"新增 {len(new_chunks)} 个片段，总向量数: {self.embeddings.shape[0]}")


def build_cited_context(results, doc_name="测试文档"):
    """
    把检索到的 Top-K 片段，转成大模型能看懂的引用上下文。
    例：
    [来源：测试文档-第5段] RAG技术是检索增强生成的缩写...
    [来源：测试文档-第12段] 它由两部分组成：检索器和生成器...
    """
    context_parts = []
    for rank, (idx, score, text) in enumerate(results, start=1):
        # 替换换行符为空格，清理文本
        clean_text = text.replace("\n", " ").strip()
        # 构建引用标签（严格按照你的要求：【来源：文档名-第X段】）
        citation = f"【来源：{doc_name}-第{idx}段】"
        context_parts.append(f"{citation} {clean_text}")

    # 用两个换行分隔不同片段
    return "\n\n".join(context_parts)


def answer_with_citations(query, results, doc_name="测试文档"):
    """
    输入用户问题 + 检索结果，输出带引用的回答。
    """
    # 步骤 A：构建上下文
    context = build_cited_context(results, doc_name)

    # 步骤 B：设计 System Prompt（第一性原理：强制约束）
    system_prompt = f"""你是一个精准的文档问答助手。请严格遵循以下规则：
1. 只能根据下方提供的“参考上下文”回答问题。
2. 如果上下文中没有相关信息，请直接回答“抱歉，文档中没有提及相关内容。”
3. 回答中**必须**在每句话末尾或事实后面，附上对应的引用标签（例如【来源：文档名-第X段】)。
4. 引用标签必须与上下文中提供的完全一致。
5. 不要编造任何上下文里没有的内容。

--- 参考上下文开始 ---
{context}
--- 参考上下文结束 ---
"""

    # 步骤 C：调用 API
    client = OpenAI(
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    )

    response = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"问题：{query}"},
        ],
        temperature=0.3,  # 温度越低越严谨，减少幻觉
        max_tokens=500,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    # 1. 创建检索器对象
    retriever = DocumentRetriever()

    # 2. 告诉它你的文档在哪里（喂数据，执行切块+向量化）
    # 注意：Path(__file__).parent 表示“当前文件所在的文件夹”
    docx_path = Path(__file__).parent / "测试文档.docx"

    # 检查文件是否存在
    if not docx_path.exists():
        print(f"错误：找不到文档！请确保 {docx_path} 存在")
        exit(1)

    # 执行索引（这会打印一堆进度信息，并消耗一点时间）
    retriever.index_document(docx_path)

    # 3. 进入问答循环（不断问问题）
    print("\n" + "=" * 50)
    print("准备就绪！请输入你的问题（输入 'q' 退出）")
    print("=" * 50)

    while True:
        query = input("\n💬 你: ")
        if query.lower() == "q":
            break

        # 1. 先检索（拿到 Top-K 原文）
        results = retriever.retrieve(query, top_k=3)

        # 2. 打印检索到的原文（你自己已经写了，保留）
        print("\n📚 检索到的原始片段：")
        for rank, (idx, score, text) in enumerate(results, start=1):
            print(f"  [{rank}] 得分 {score:.3f}: {text[:80]}...")

        # 3. ✨ 新增：调用大模型生成带引用的答案
        print("\n🤖 正在生成带引用的答案...")
        answer = answer_with_citations(
            query=query,
            results=results,
            doc_name="测试文档",  # 可以改成动态获取文件名
        )

        print("\n" + "=" * 50)
        print("💡 最终答案（带引用）：")
        print(answer)
        print("=" * 50)
