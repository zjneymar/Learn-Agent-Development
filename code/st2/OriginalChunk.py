import re
from pathlib import Path
from typing import List

from docx import Document


# ---------- 读取 Word 文档 ----------
def read_docx(file_path: str) -> str:
    """读取 .docx 文件，返回纯文本（段落之间用换行分隔）"""
    doc = Document(file_path)
    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs)


# ---------- 手写 chunk（带重叠） ----------
def semantic_chunk(
    text: str, max_chars: int = 350, overlap_chars: int = 35
) -> List[str]:
    """
    按句子边界切片，相邻 chunk 之间至少有 overlap_chars 字符的重叠。
    """
    sentences = re.split(r"(?<=[。！？\n])", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks = []
    current_chunk = ""
    overlap = ""
    for sent in sentences:
        # 如果当前sent+current_chunk大于最大长度
        if len(current_chunk) + len(sent) > max_chars - overlap_chars:
            if current_chunk:
                # chunks为空，第一次不需要加入重叠（第一个chunk长度为max-overlap）
                if not chunks:
                    chunks.append(current_chunk)
                    overlap = current_chunk
                # chunks非空要考虑到overlap
                else:
                    # 将overlap字符字数加入目前的chunk
                    chunks.append(overlap[-overlap_chars:] + current_chunk)
                    overlap = current_chunk

            # 如果当前sent直接大于max-overlop，暂时保留(后续改进)
            if len(sent) > max_chars - overlap_chars:
                chunks.append(overlap[-overlap_chars:] + sent)
                overlap = sent

            # sent在Max-overlop范围内，则成为新的current_chunk
            current_chunk = sent

        else:
            current_chunk += sent

    # 循环结束后，如果 current_chunk 还有内容，把它作为最后一块存进去
    if current_chunk:
        if not chunks:
            # 如果 chunks 为空（比如文本很短，从未触发分割），直接添加
            chunks.append(current_chunk)
        else:
            # 非空时，加上上一个块的尾部重叠
            chunks.append(overlap[-overlap_chars:] + current_chunk)

    return chunks


# ------------------- 示例演示 -------------------
if __name__ == "__main__":
    docx_path = Path(__file__).parent / "测试文档.docx"

    if not docx_path.exists():
        print(f"请将 Word 文档放到 {docx_path}")
        exit(1)

    full_text = read_docx(str(docx_path))

    chunks = semantic_chunk(full_text)
    for chunk in chunks:
        print(f"{chunk}\n")
