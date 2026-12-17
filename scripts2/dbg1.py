import sys
from pathlib import Path

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
sys.path.insert(0, str(ROOT / ".ezness" / "offline_stubs"))
sys.path.insert(0, str(ROOT / "PaperQA-main"))
sys.path.insert(0, str(ROOT))

from paperqa.chunker import chunk_pages
from paperqa.pdf_parser import parse_pdf
from paperqa.retriever import HybridRetriever
from scripts.retrieval_check import LocalHashEmbedder

pages = parse_pdf(str(ROOT / "PaperQA-main" / "data" / "sample" / "paperqa_demo.pdf"))
chunks = chunk_pages(pages)
emb = LocalHashEmbedder()
q = "这套系统的分块大小是多少"
w_bm25 = HybridRetriever(chunks, emb, dense_top_k=3, dense_weight=0.0, bm25_weight=1.0)
hb = w_bm25.retrieve_multi([q], top_k=4)
for h in hb:
    print("page", h["page"], "dense_sim", h["dense_sim"], "bm25", h["bm25_score"], "rrf", h["rrf_score"])
print("bm25 ranks:", w_bm25.bm25.rank(q, top_k=3))
print("pages:", [c["page"] for c in chunks], "lens", [len(c["text"]) for c in chunks])
