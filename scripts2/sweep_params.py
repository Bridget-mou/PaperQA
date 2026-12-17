"""参数扫描：dense_weight / bm25_top_k / dense_min_sim / 重排 开关是否真的改变检索结果。

向量：优先用本地 Ollama 的真实语义向量（qwen3-embedding 1024 维）；
      探测不到才回落内置哈希向量（此时数值仅证明开关生效，不代表语义效果）。
重排：本地 mock（无百炼 key），仅验证链路。
"""
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
sys.path.insert(0, str(ROOT / "PaperQA-main"))
sys.path.insert(0, str(ROOT))

from paperqa.chunker import chunk_pages  # noqa: E402
from paperqa.config import Settings  # noqa: E402
from paperqa.pdf_parser import parse_pdf  # noqa: E402
from paperqa.reranker import Reranker  # noqa: E402
from paperqa.retriever import HybridRetriever  # noqa: E402
from scripts.retrieval_check import (  # noqa: E402
    OLLAMA_BASE,
    LocalHashEmbedder,
    _ollama_embed_model,
    first_gold_rank,
    start_mock_rerank,
)

pdf = ROOT / "PaperQA-main" / "data" / "sample" / "paperqa_demo.pdf"
pages = parse_pdf(str(pdf))
chunks = chunk_pages(pages)
ts = json.loads((ROOT / "PaperQA-main" / "eval" / "testset.sample.json").read_text(encoding="utf-8"))
qs = ts["questions"]

settings = Settings()
model = _ollama_embed_model()
if model:
    from paperqa.embeddings import Embedder

    embedder = Embedder(settings.with_overrides(
        embedding_api_key="ollama", embedding_base_url=OLLAMA_BASE, embedding_model=model))
    embed_desc = f"本地 Ollama 语义向量 {model}"
else:
    embedder = LocalHashEmbedder()
    embed_desc = "内置字符 n-gram 哈希向量（非语义）"
print("向量：", embed_desc)

base_url, srv = start_mock_rerank()
rr_settings = Settings().with_overrides(rerank_base_url=base_url, embedding_api_key="mock-key", rerank_trust_env=False)
reranker = Reranker(rr_settings)

configs = [
    ("dense_weight=0 (纯词法)", dict(dense_weight=0.0, bm25_weight=1.0)),
    ("dense_weight=0.5", dict(dense_weight=0.5, bm25_weight=1.0)),
    ("等权 1.0 (默认)", dict(dense_weight=1.0, bm25_weight=1.0)),
    ("dense_weight=2.0", dict(dense_weight=2.0, bm25_weight=1.0)),
    ("bm25_weight=0 (纯稠密)", dict(dense_weight=1.0, bm25_weight=0.0)),
    ("bm25_top_k=24", dict(dense_weight=1.0, bm25_weight=1.0, bm25_top_k=24)),
    ("dense_min_sim=0.5", dict(dense_weight=1.0, bm25_weight=1.0, dense_min_sim=0.5)),
    ("等权 + 重排", dict(dense_weight=1.0, bm25_weight=1.0), True),
]

rows = []
for item in configs:
    name, kw = item[0], item[1]
    use_rr = len(item) > 2
    retr = HybridRetriever(chunks, embedder, dense_top_k=settings.dense_top_k, rrf_k=settings.rrf_k, **kw)
    hits_n, ranks, applied, applicable = 0, [], 0, 0
    per_q = []
    for q in qs:
        gold = q.get("gold_pages", [])
        hits = retr.retrieve_multi([q["question"]], top_k=4)
        if use_rr and len(hits) > 1:
            hits = reranker.rerank(q["question"], hits, top_n=4)
            applied += 1 if any(h.get("rerank_applied") for h in hits) else 0
        per_q.append([h["page"] for h in hits])
        if gold:
            applicable += 1
            r = first_gold_rank([h["page"] for h in hits], gold)
            if r is not None:
                hits_n += 1
                ranks.append(r)
    rows.append({
        "config": name,
        "applicable": applicable,
        "hit@4": round(hits_n / max(1, applicable), 3),
        "mean_first_gold_rank": round(sum(ranks) / max(1, len(ranks)), 2),
        "rerank_applied": applied,
        "pages": per_q,
    })

for r in rows:
    print(f"  {r['config']:<24} hit@4={r['hit@4']:<5} 平均首个gold名次={r['mean_first_gold_rank']:<5} 重排生效={r['rerank_applied']}")

out = ROOT / "deliverables"
out.mkdir(exist_ok=True)
(out / "第3份_检索参数扫描.csv").write_text(
    f"# 向量后端：{embed_desc}\n"
    + "配置,适用题数,hit@4,平均首个gold名次,重排生效题数\n"
    + "\n".join(
        f"{r['config']},{r['applicable']},{r['hit@4']},{r['mean_first_gold_rank']},{r['rerank_applied']}" for r in rows
    ) + "\n", encoding="utf-8-sig")
(out / "第3份_检索参数扫描.json").write_text(
    json.dumps({"embed_backend": embed_desc, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
print("-> deliverables/第3份_检索参数扫描.csv / .json")
srv.shutdown()
