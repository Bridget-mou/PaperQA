"""离线参数扫描：验证 dense_weight / bm25_top_k / dense_min_sim / 重排 开关是否真的改变结果。

注意：离线用哈希向量 + mock 重排，数值只证明「开关生效、可复现」，不代表真实语义效果。
"""
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
sys.path.insert(0, str(ROOT / ".ezness" / "offline_stubs"))
sys.path.insert(0, str(ROOT / "PaperQA-main"))
sys.path.insert(0, str(ROOT))

from paperqa.chunker import chunk_pages  # noqa: E402
from paperqa.config import Settings  # noqa: E402
from paperqa.pdf_parser import parse_pdf  # noqa: E402
from paperqa.reranker import Reranker  # noqa: E402
from paperqa.retriever import HybridRetriever  # noqa: E402
from scripts.retrieval_check import LocalHashEmbedder, first_gold_rank, start_mock_rerank  # noqa: E402

pdf = ROOT / "PaperQA-main" / "data" / "sample" / "paperqa_demo.pdf"
pages = parse_pdf(str(pdf))
chunks = chunk_pages(pages)
emb = LocalHashEmbedder()
ts = json.loads((ROOT / "PaperQA-main" / "eval" / "testset.sample.json").read_text(encoding="utf-8"))
qs = ts["questions"]

base_url, srv = start_mock_rerank()
settings = Settings().with_overrides(rerank_base_url=base_url, embedding_api_key="mock", rerank_trust_env=False)
reranker = Reranker(settings)

configs = [
    ("dense_weight=0 (纯词法)", dict(dense_weight=0.0, bm25_weight=1.0)),
    ("dense_weight=0.5", dict(dense_weight=0.5, bm25_weight=1.0)),
    ("等权 1.0 (默认)", dict(dense_weight=1.0, bm25_weight=1.0)),
    ("dense_weight=2.0", dict(dense_weight=2.0, bm25_weight=1.0)),
    ("bm25_top_k=24", dict(dense_weight=1.0, bm25_weight=1.0, bm25_top_k=24)),
    ("dense_min_sim=0.9", dict(dense_weight=1.0, bm25_weight=1.0, dense_min_sim=0.9)),
    ("等权 + 重排", dict(dense_weight=1.0, bm25_weight=1.0), True),
]

rows = []
for item in configs:
    name, kw = item[0], item[1]
    use_rr = len(item) > 2
    retr = HybridRetriever(chunks, emb, dense_top_k=settings.dense_top_k, rrf_k=settings.rrf_k, **kw)
    hits_n, ranks, applied, applicable = 0, [], 0, 0
    for q in qs:
        gold = q.get("gold_pages", [])
        hits = retr.retrieve_multi([q["question"]], top_k=4)
        if use_rr and len(hits) > 1:
            hits = reranker.rerank(q["question"], hits, top_n=4)
            applied += 1 if any(h.get("rerank_applied") for h in hits) else 0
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
    })

print(json.dumps(rows, ensure_ascii=False, indent=1))
(ROOT / "deliverables" / "第3份_检索参数扫描_离线.csv").write_text(
    "配置,适用题数,hit@4,平均首个gold名次,重排生效题数\n" + "\n".join(
        f"{r['config']},{r['applicable']},{r['hit@4']},{r['mean_first_gold_rank']},{r['rerank_applied']}" for r in rows
    ) + "\n", encoding="utf-8-sig")
srv.shutdown()
