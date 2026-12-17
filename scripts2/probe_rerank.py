import json
import sys
from pathlib import Path

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
sys.path.insert(0, str(ROOT / ".ezness" / "offline_stubs"))
sys.path.insert(0, str(ROOT / "PaperQA-main"))
sys.path.insert(0, str(ROOT))

from scripts.retrieval_check import start_mock_rerank  # noqa: E402

from paperqa.config import Settings  # noqa: E402
from paperqa.reranker import Reranker  # noqa: E402

base, srv = start_mock_rerank()
s = Settings().with_overrides(rerank_base_url=base, embedding_api_key="mock")
rr = Reranker(s)
hits = [
    {"text": "the moon is very far away", "page": 2},
    {"text": "chunk size is 800 tokens with 10% overlap", "page": 1},
]
out = rr.rerank("chunk size overlap", hits, top_n=2)
print("applied:", [h.get("rerank_applied") for h in out], [h["page"] for h in out], [h.get("rerank_score") for h in out])
print("err:", rr.last_error)

# 错误路径：指向不可达端口 -> 必须降级且不抛异常
bad = Reranker(Settings().with_overrides(rerank_base_url="http://127.0.0.1:1", embedding_api_key="x", rerank_timeout=1))
out2 = bad.rerank("q", hits, top_n=2)
print("fallback:", [h.get("rerank_applied") for h in out2], [h["page"] for h in out2], "err:", bad.last_error)
srv.shutdown()
