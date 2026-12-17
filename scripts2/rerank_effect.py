"""重排环节验证 + 上下游名次对照。

向量：本地 Ollama 真实语义向量（探不到则回落哈希向量）。
重排：本地 mock（无百炼 key），证明链路接通、rerank_applied 标记、输出按分数降序、
      失败可降级；并给出「逆序（最坏）/ gold 置顶（oracle 上界）」名次区间，
      说明重排这一环的收益空间。真实 gte-rerank-v2 分数需百炼 key，暂缺。
"""
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
sys.path.insert(0, str(ROOT / "PaperQA-main"))
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

pdf = ROOT / "PaperQA-main" / "data" / "sample" / "paperqa_demo.pdf"
chunks = chunk_pages(parse_pdf(str(pdf)))
qs = json.loads((ROOT / "PaperQA-main" / "eval" / "testset.sample.json").read_text(encoding="utf-8"))["questions"]

settings = Settings()
model = _ollama_embed_model()
if model:
    from paperqa.embeddings import Embedder

    embedder = Embedder(settings.with_overrides(
        embedding_api_key="ollama", embedding_base_url=OLLAMA_BASE, embedding_model=model))
    embed_desc = f"本地 Ollama 语义向量 {model}"
else:
    embedder = LocalHashEmbedder()
    embed_desc = "内置哈希向量（非语义）"
print("向量：", embed_desc)

base_url, srv = start_mock_rerank()
rr_settings = Settings().with_overrides(rerank_base_url=base_url, embedding_api_key="mock-key", rerank_trust_env=False)
reranker = Reranker(rr_settings)
retr = HybridRetriever(chunks, embedder, dense_top_k=settings.dense_top_k, rrf_k=settings.rrf_k)

detail, applied_cnt, rewritten_cnt, sorted_ok = [], 0, 0, 0
for q in qs:
    gold = q.get("gold_pages", [])
    fused = retr.retrieve_multi([q["question"]], top_k=settings.rerank_pool)
    fused_pages = [h["page"] for h in fused]
    rr = reranker.rerank(q["question"], fused, top_n=4)
    rr_pages = [h["page"] for h in rr]
    ok = any(h.get("rerank_applied") for h in rr)
    applied_cnt += 1 if ok else 0
    rewritten_cnt += 1 if rr_pages != fused_pages[: len(rr_pages)] else 0
    scores = [h.get("rerank_score") for h in rr]
    sorted_ok += 1 if scores == sorted(scores, reverse=True) else 0

    top4 = fused[:4]
    inv_pages = [h["page"] for h in list(reversed(top4))]
    oracle = [h["page"] for h in top4]
    if gold and any(p in gold for p in oracle):
        gi = next(i for i, p in enumerate(oracle) if p in gold)
        oracle = [oracle[gi]] + [p for i, p in enumerate(oracle) if i != gi]

    detail.append({
        "qid": q["id"], "gold_pages": gold,
        "融合池页码": fused_pages,
        "mock重排Top4页码": rr_pages,
        "重排生效": ok,
        "输出按rerank分数降序": scores == sorted(scores, reverse=True),
        "rerank_scores": scores,
        "融合排序名次": first_gold_rank(fused_pages, gold) if gold else None,
        "mock重排名次": first_gold_rank(rr_pages, gold) if gold else None,
        "逆序(最坏)名次": first_gold_rank(inv_pages, gold) if gold else None,
        "oracle(上界)名次": first_gold_rank(oracle, gold) if gold else None,
    })

applicable = [d for d in detail if d["gold_pages"]]
mean_of = lambda key: round(sum(d[key] for d in applicable if d[key]) / max(1, len([d for d in applicable if d[key]])), 2)
summary = {
    "向量后端": embed_desc,
    "重排后端": "本地 mock（词面覆盖率代理，非 gte-rerank）",
    "题数": len(qs),
    "重排生效题数": applied_cnt,
    "输出按rerank分数降序题数": sorted_ok,
    "mock重排改写顺序题数": rewritten_cnt,
    "平均首个gold名次": {
        "融合排序": mean_of("融合排序名次"),
        "mock重排": mean_of("mock重排名次"),
        "逆序(最坏)": mean_of("逆序(最坏)名次"),
        "oracle(上界)": mean_of("oracle(上界)名次"),
    },
}
print(json.dumps(summary, ensure_ascii=False, indent=1))
for d in detail:
    print(f"{d['qid']:<3} 融合={d['融合池页码']} → rerankTop4={d['mock重排Top4页码']} "
          f"gold={d['gold_pages']} 名次 融合{d['融合排序名次']}/mock{d['mock重排名次']}"
          f"/逆序{d['逆序(最坏)名次']}/oracle{d['oracle(上界)名次']}")

out = ROOT / "deliverables"
out.mkdir(exist_ok=True)
(out / "第3份_重排效果.json").write_text(
    json.dumps({"summary": summary, "detail": detail}, ensure_ascii=False, indent=2), encoding="utf-8")

rows = applicable
labels = [d["qid"] for d in rows]
series = [
    ("融合排序（改进前）", "融合排序名次", "#8FAADC"),
    ("mock 重排（链路验证）", "mock重排名次", "#1F3864"),
    ("逆序重排（最坏下界）", "逆序(最坏)名次", "#BFBFBF"),
    ("gold 置顶（oracle 上界）", "oracle(上界)名次", "#ED7D31"),
]
fig, ax = plt.subplots(figsize=(10, 4.4), dpi=150)
x = range(len(labels))
w = 0.2
for k, (name, key, color) in enumerate(series):
    ax.bar([i + (k - 1.5) * w for i in x], [d[key] or 0 for d in rows], w, label=name, color=color)
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("gold 页首次出现名次（越小越好）")
ax.set_title("重排环节的上下界：gold 页名次可变区间（真实语义向量 + 本地 mock 重排）", fontsize=11)
ax.set_ylim(0, max([d[k] or 0 for d in rows for _, kk, _ in series for k in [kk]] + [1]) + 1)
ax.legend(fontsize=8, ncol=2)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
png = out / "第3份_重排效果.png"
fig.savefig(png)
print("图 ->", png)
srv.shutdown()
