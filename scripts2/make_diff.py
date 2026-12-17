"""生成 第3份 改动 diff（原版 zip 内容 vs 当前工作区）。"""
import difflib
from pathlib import Path

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
ORIG = ROOT / ".ezness" / "orig" / "PaperQA-main"
CUR = ROOT / "PaperQA-main"

FILES = [
    "paperqa/config.py",
    "paperqa/vector_index.py",
    "paperqa/retriever.py",
    "paperqa/library_retriever.py",
    "paperqa/reranker.py",
    "paperqa/pipeline.py",
    "scripts/retrieval_check.py",
]

out_lines = []
for rel in FILES:
    a = (ORIG / rel).read_text(encoding="utf-8").splitlines(keepends=True) if (ORIG / rel).exists() else []
    b = (CUR / rel).read_text(encoding="utf-8").splitlines(keepends=True)
    d = list(difflib.unified_diff(a, b, fromfile=f"原版/{rel}", tofile=f"改进后/{rel}", n=3))
    out_lines.extend(d)
    print(f"{rel}: {'新增文件' if not a else str(sum(1 for x in d if x.startswith('+') and not x.startswith('+++')))} 增行 / "
          f"{sum(1 for x in d if x.startswith('-') and not x.startswith('---'))} 删行")

dest = ROOT / "deliverables"
dest.mkdir(exist_ok=True)
(dest / "第3份_检索与重排_改动diff.patch").write_text("".join(out_lines), encoding="utf-8")
print("diff ->", dest / "第3份_检索与重排_改动diff.patch")
