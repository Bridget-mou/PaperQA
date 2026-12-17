from pathlib import Path

from pptx import Presentation

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
p = Presentation(str(ROOT / "deliverables" / "第3份_P05_P06_检索与重排.pptx"))
W, H = p.slide_width, p.slide_height
print("slides", len(p.slides), round(W / 914400, 2), "x", round(H / 914400, 2))
for i, s in enumerate(p.slides, 1):
    bad = [sh.name for sh in s.shapes
           if sh.left < 0 or sh.top < 0 or sh.left + sh.width > W or sh.top + sh.height > H]
    print(f"slide {i}: shapes={len(s.shapes)} 越界={bad}")
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            print("   ", repr(sh.text_frame.text[:70]))
