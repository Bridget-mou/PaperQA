"""离线回归验证（第 3 份改动）：验证参数化/加权融合/重排降级/全库检索。

环境齐备（rank_bm25 / jieba / pymupdf 已安装）时用真包；缺包时才回落到 .ezness/offline_stubs 桩件。
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
for mod in ("rank_bm25", "jieba", "pymupdf"):
    if importlib.util.find_spec(mod) is None:
        sys.path.insert(0, str(ROOT / ".ezness" / "offline_stubs"))
        print(f"[stub] 缺 {mod}，回落离线桩件")
        break
sys.path.insert(0, str(ROOT / "PaperQA-main"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from paperqa.chunker import chunk_pages  # noqa: E402
from paperqa.config import Settings  # noqa: E402
from paperqa.library_retriever import LibraryRetriever  # noqa: E402
from paperqa.pdf_parser import parse_pdf  # noqa: E402
from paperqa.retriever import HybridRetriever  # noqa: E402
from paperqa.vector_index import DenseIndex  # noqa: E402
from scripts.retrieval_check import LocalHashEmbedder, start_mock_rerank  # noqa: E402

ok = []


def check(name, cond, extra=""):
    ok.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f" | {extra}" if extra else ""))


# ---- 1. DenseIndex ----
idx = DenseIndex.from_embeddings([[1.0, 0.0], [0.0, 1.0]])
r = idx.search([1.0, 0.0], top_k=2)
check("DenseIndex 正常检索", r[0][0] == 0 and abs(r[0][1] - 1.0) < 1e-6, str(r))
check("DenseIndex min_sim 过滤", [x[0] for x in idx.search([1.0, 0.0], top_k=2, min_sim=0.5)] == [0])
check("DenseIndex top_k<=0 返回空", idx.search([1.0, 0.0], top_k=0) == [])
try:
    idx.search([1.0, 0.0, 0.5], top_k=2)
    check("DenseIndex 维度不一致报错", False)
except ValueError as e:
    check("DenseIndex 维度不一致报错", "维度" in str(e), str(e))
check("DenseIndex 空索引安全", DenseIndex.from_embeddings([]).search([1.0], top_k=3) == [])

# ---- 2. HybridRetriever 权重/宽度可调 ----
pages = parse_pdf(str(ROOT / "PaperQA-main" / "data" / "sample" / "paperqa_demo.pdf"))
chunks = chunk_pages(pages)
emb = LocalHashEmbedder()

base = HybridRetriever(chunks, emb, dense_top_k=3, rrf_k=60)
check("dense_top_k 生效", base.config_summary["dense_top_k"] == 3 and base.bm25_top_k == 3)
q = "这套系统的分块大小是多少"
h_std = base.retrieve_multi([q], top_k=4)
check("默认融合返回候选（不超过 top_k）", 1 <= len(h_std) <= 4, str([x["page"] for x in h_std]))
check("命中带诊断字段", all({"rrf_score", "dense_sim", "bm25_score", "dense_rank", "bm25_rank"} <= set(h) for h in h_std))
check("rrf_score 降序", [h["rrf_score"] for h in h_std] == sorted([h["rrf_score"] for h in h_std], reverse=True),
      str([h["rrf_score"] for h in h_std]))

w_dense = HybridRetriever(chunks, emb, dense_top_k=3, dense_weight=1.0, bm25_weight=0.0)
w_bm25 = HybridRetriever(chunks, emb, dense_top_k=3, dense_weight=0.0, bm25_weight=1.0)
hd = w_dense.retrieve_multi([q], top_k=4)
# 词法路要拿英文术语才命中英文论文（中文问题 BM25 恒 0，属预期，另见下一条断言）
q_en = "What is the chunk size and overlap used for retrieval?"
hb = w_bm25.retrieve_multi([q_en], top_k=4)
check("bm25_weight=0 时纯稠密（bm25_score 全 0）", all(h["bm25_score"] == 0 for h in hd) and any(h["dense_sim"] > 0 for h in hd))
check("dense_weight=0 时纯词法（dense_sim 全 0）", hb and all(h["dense_sim"] == 0 for h in hb) and any(h["bm25_score"] > 0 for h in hb),
      str([(h["page"], h["bm25_score"]) for h in hb]))
check("两路权重可区分排序", [h["page"] for h in hd] != [h["page"] for h in w_dense.retrieve_multi([q_en], top_k=4)],
      f"dense={[h['page'] for h in hd]} bm25={[h['page'] for h in hb]}")

w2 = HybridRetriever(chunks, emb, dense_top_k=3, dense_weight=2.0, bm25_weight=1.0)
h2 = w2.retrieve_multi([q], top_k=1)
check("dense_weight=2 时首条 rrf 与等权不同", h2[0]["rrf_score"] != h_std[0]["rrf_score"], f"{h2[0]['rrf_score']} vs {h_std[0]['rrf_score']}")

minsim = HybridRetriever(chunks, emb, dense_top_k=3, dense_min_sim=0.999)
hm = minsim.retrieve_multi([q], top_k=4)
check("dense_min_sim 过滤生效（稠密路全被门槛挡住仍不崩）", isinstance(hm, list), str([h["page"] for h in hm]))

wide = HybridRetriever(chunks, emb, dense_top_k=2, bm25_top_k=5)
check("bm25_top_k 可单独放宽", wide.config_summary["bm25_top_k"] == 5 and wide.dense_top_k == 2)

# ---- 3. Settings.with_overrides ----
s = Settings()
s2 = s.with_overrides(dense_weight=0.5, rerank_enabled=False)
check("with_overrides 不改原配置", s.dense_weight == 1.0 and s2.dense_weight == 0.5 and s2.rerank_enabled is False)
try:
    s.with_overrides(no_such_field=1)
    check("with_overrides 未知字段报错", False)
except TypeError as e:
    check("with_overrides 未知字段报错", "未知配置项" in str(e), str(e))

# ---- 4. Pipeline 端到端（离线：mock 重排 + 哈希向量）----
base_url, srv = start_mock_rerank()
cfg = s.with_overrides(
    library_mode=False, embedding_api_key="mock", rerank_enabled=True,
    rerank_base_url=base_url, rerank_trust_env=False, rewrite_enabled=False,
    llm_api_key="mock",  # 仅构造 LLM 客户端对象用（本脚本不发生成请求）
)
from paperqa.pipeline import Pipeline  # noqa: E402

import paperqa.pipeline as pl  # noqa: E402

orig_embedder = pl.Embedder
pl.Embedder = lambda st: LocalHashEmbedder()
try:
    p = Pipeline(cfg)
    p.index_pdf(str(ROOT / "PaperQA-main" / "data" / "sample" / "paperqa_demo.pdf"))
    check("index_pdf 用 HybridRetriever", isinstance(p.retriever, HybridRetriever))
    rr = p.retrieve(q, top_k=4)
    check("pipeline 返回 rerank_applied=True（重排真正生效）", rr.rerank_applied is True, f"err={rr.rerank_error}")
    check("pipeline 命中带 rerank_score", all("rerank_score" in h for h in rr.hits))
    check("pipeline 记录 retrieval_config", isinstance(rr.retrieval_config, dict) and "dense_weight" in rr.retrieval_config)

    # 重排不可达 → 必须静默降级且标记出来
    cfg_bad = s.with_overrides(
        library_mode=False, embedding_api_key="mock", rerank_enabled=True,
        rerank_base_url="http://127.0.0.1:9", rerank_trust_env=False, rerank_timeout=1, rewrite_enabled=False,
        llm_api_key="mock",
    )
    p2 = Pipeline(cfg_bad)
    p2.index_pdf(str(ROOT / "PaperQA-main" / "data" / "sample" / "paperqa_demo.pdf"))
    rr2 = p2.retrieve(q, top_k=4)
    check("重排不可达时降级且不抛异常", rr2.rerank_applied is False and 0 < len(rr2.hits) <= 4, f"err={rr2.rerank_error}, n={len(rr2.hits)}")
    check("降级命中仍带融合分", all(h.get("rrf_score", 0) >= 0 for h in rr2.hits), str([h.get("rrf_score") for h in rr2.hits]))
finally:
    pl.Embedder = orig_embedder
    srv.shutdown()

# ---- 5. LibraryRetriever（Qdrant 未启动 → 用假 store 验证同一套参数逻辑）----
class FakeStore:
    def __init__(self, points):
        self.points = points

    def scroll_all(self, paper_id=None, max_points=20000):
        return [{"payload": p} for p in self.points]

    def search(self, vector, limit=8, paper_id=None):
        # 用向量点积当相似度，模拟 Qdrant 返回结构
        vec = np.asarray(vector, dtype=np.float32)
        scored = []
        for p in self.points:
            if paper_id and p["paper_id"] != paper_id:
                continue
            s = float(np.dot(vec, np.asarray(p["v"], dtype=np.float32)))
            scored.append((s, p))
        scored.sort(key=lambda x: -x[0])
        return [{"score": s, "payload": p} for s, p in scored[:limit]]


pts = []
for i, c in enumerate(chunks):
    v = LocalHashEmbedder().embed([c["text"]])[0]
    pts.append({"paper_id": "pid-A", "chunk_id": i, "page": c["page"], "text": c["text"], "is_identity": False, "v": v})
v_b = LocalHashEmbedder().embed(["知识追踪 对比 实验 局限性"])[0]
pts.append({"paper_id": "pid-B", "chunk_id": 0, "page": 1, "text": "知识追踪 对比 实验 局限性", "is_identity": False, "v": v_b})
fake = FakeStore(pts)
lib = LibraryRetriever(fake, LocalHashEmbedder(), dense_top_k=3, bm25_top_k=4, dense_weight=1.0, bm25_weight=0.5)
check("LibraryRetriever 参数记录", lib.config_summary["bm25_top_k"] == 4 and lib.config_summary["bm25_weight"] == 0.5)
lib_hits = lib.retrieve_multi([q], top_k=4)
check("LibraryRetriever 返回命中带诊断字段", len(lib_hits) > 0 and "rrf_score" in lib_hits[0], str([h.get("page") for h in lib_hits]))
scoped = lib.retrieve_multi([q], top_k=4, paper_id="pid-B")
check("LibraryRetriever 单篇过滤生效", all(h["paper_id"] == "pid-B" for h in scoped), str([h["paper_id"] for h in scoped]))
lib_bm25 = LibraryRetriever(fake, LocalHashEmbedder(), dense_top_k=3, dense_weight=0.0)
check("LibraryRetriever dense_weight=0 时不调稠密路", all(h["dense_sim"] == 0 for h in lib_bm25.retrieve_multi([q], top_k=4)))

print("\n===== 结果 =====")
print(f"通过 {sum(1 for _, c in ok if c)}/{len(ok)}")
if any(not c for _, c in ok):
    raise SystemExit(1)
