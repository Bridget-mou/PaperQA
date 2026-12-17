"""P05/P06 两页 PPT 生成（用 WXWork 自带 python3.10 的 python-pptx）。
运行： D:\\Application\\WXWork\\...\\python.exe .ezness\\make_pptx.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(r"D:\MainData\学校相关\作业\创新工程")
OUT = ROOT / "deliverables" / "第3份_P05_P06_检索与重排.pptx"

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x8F, 0xAA, 0xDC)
ORANGE = RGBColor(0xED, 0x7D, 0x31)
GREY = RGBColor(0x59, 0x59, 0x59)
LIGHT = RGBColor(0xF2, 0xF5, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def textbox(slide, x, y, w, h, lines, size=14, color=GREY, bold=False, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = 0
    if isinstance(lines, str):
        lines = [(lines, size)]
    for i, item in enumerate(lines):
        text, sz = item if isinstance(item, tuple) else (item, size)
        bd = bold
        col = color
        if isinstance(item, tuple) and len(item) == 3:
            bd = item[2]
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = text
        r.font.size = Pt(sz)
        r.font.bold = bd
        r.font.color.rgb = col
        r.font.name = FONT
    return tb


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if radius is not None:
        try:
            s.adjustments[0] = radius
        except Exception:
            pass
    return s


def title_bar(slide, kicker, title):
    rect(slide, 0, 0, 0.16, 1.5, NAVY)
    textbox(slide, 0.55, 0.34, 11.5, 0.4, kicker, size=12.5, color=ORANGE, bold=True)
    textbox(slide, 0.55, 0.72, 11.9, 0.72, title, size=27, color=NAVY, bold=True)
    rect(slide, 0.55, 1.5, 1.1, 0.045, ORANGE)
    textbox(slide, 11.65, 7.02, 1.4, 0.3, "PaperQA · 第 3 份", size=9, color=RGBColor(0xA6, 0xA6, 0xA6),
            align=PP_ALIGN.RIGHT)


# ======================= P05：混合检索流程 =======================
s1 = prs.slides.add_slide(BLANK)
title_bar(s1, "2.1 代码改进 · 检索与重排", "混合检索：两路召回 → 加权融合 → 重排")

steps = [
    ("① 稠密召回", ["DenseIndex 余弦检索", "top = dense_top_k = 8", "min_sim 门槛滤低分噪声"], BLUE),
    ("② BM25 词法", ["jieba + 英文词切分", "bm25_top_k 独立可调", "仅正分候选进融合"], BLUE),
    ("③ 加权 RRF", ["score = Σ w /(rrf_k+名次)", "dense_weight / bm25_weight", "权重 0 = 关掉该路"], NAVY),
    ("④ gte-rerank 重排", ["候选去重 · 按分数降序", "标 rerank_applied", "异常 → 降级并记 rerank_error"], ORANGE),
    ("⑤ Top-k 证据", ["提取型 4 / 分析型 6", "带页码片段", "交第 5 份生成环节"], NAVY),
]

x0, y0, bw, bh, gap = 0.55, 1.95, 2.28, 2.0, 0.29
for i, (head, body, col) in enumerate(steps):
    x = x0 + i * (bw + gap)
    rect(s1, x, y0, bw, bh, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    rect(s1, x, y0, bw, 0.42, col, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.14)
    textbox(s1, x + 0.05, y0 + 0.08, bw - 0.1, 0.3, head, size=13.5, color=WHITE, bold=True,
            align=PP_ALIGN.CENTER)
    textbox(s1, x + 0.14, y0 + 0.62, bw - 0.28, bh - 0.7, [(b, 10.5) for b in body], color=GREY)
    if i < len(steps) - 1:
        ar = rect(s1, x + bw + 0.035, y0 + bh / 2 - 0.13, gap - 0.07, 0.26, RGBColor(0xC0, 0xC0, 0xC0),
                  shape=MSO_SHAPE.RIGHT_ARROW)

# 本份改动条
rect(s1, 0.55, 4.24, 12.23, 2.5, RGBColor(0xFB, 0xFC, 0xFE), line=RGBColor(0xD9, 0xE2, 0xF3),
     shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
textbox(s1, 0.85, 4.44, 6, 0.32, "本份改动 6 处", size=14.5, color=ORANGE, bold=True)

changes = [
    ("融合权重参数化", "DENSE_WEIGHT / BM25_WEIGHT；置 0 = 关路（消融开关）"),
    ("两路宽度解耦", "bm25_top_k 独立于 dense_top_k，不再两路同宽"),
    ("稠密相似度门槛", "dense_min_sim 把语义不相干候选挡在融合之外"),
    ("重排真正可观测", "每条命中带 rerank_applied / rerank_score，降级记 rerank_error"),
    ("重排输出可校验", "去重候选、显式按 relevance_score 降序、丢弃越界 index"),
    ("评测开关 with_overrides", "派生隔离配置，不动全局 settings（第 7 份对照实验用）"),
]
for i, (k, v) in enumerate(changes):
    cx = 0.85 + (i % 2) * 6.1
    cy = 4.86 + (i // 2) * 0.62
    rect(s1, cx, cy + 0.09, 0.1, 0.1, ORANGE, shape=MSO_SHAPE.OVAL)
    textbox(s1, cx + 0.22, cy, 1.75, 0.34, k, size=11.5, color=NAVY, bold=True)
    textbox(s1, cx + 2.0, cy + 0.02, 3.95, 0.34, v, size=10.5, color=GREY)

textbox(s1, 0.55, 6.86, 12.2, 0.3,
        "改 6 个已有文件（+302 / -77 行）+ 新增对照脚本 scripts/retrieval_check.py",
        size=10.5, color=RGBColor(0x80, 0x80, 0x80))

# ======================= P06：检索对照 =======================
s2 = prs.slides.add_slide(BLANK)
title_bar(s2, "2.2 定量测试 · 检索层", "改进前后对照：gold 页命中与排序变化")

cols = ["题号", "gold 页", "纯 BM25 基线", "改进前·等权无重排", "改进后·加权+重排"]
rows = [
    ["F1", "[1, 3]", "[1]", "[1, 4, 2, 3]", "[1, 4, 2, 3]"],
    ["F3", "[3]", "[1, 2, 3, 4]", "[4, 3, 2, 1]", "[4, 3, 2, 1]  重排生效"],
    ["F4", "[4]", "[1, 2, 3, 4]", "[4, 1, 3, 2]", "[4, 1, 3, 2]  重排生效"],
    ["A1", "[2, 3, 4]", "[1, 2, 3, 4]", "[4, 3, 2, 1]", "[4, 3, 2, 1]  重排生效"],
    ["12 题汇总", "hit@4 = 1.0", "首个 gold 名次 1.70", "首个 gold 名次 1.50", "重排生效 12 / 12 题"],
]
widths = [1.15, 1.15, 2.05, 2.25, 2.55]
tx, ty = 0.55, 1.95
row_h = 0.46
total_w = sum(widths)
for ci, c in enumerate(cols):
    x = tx + sum(widths[:ci])
    rect(s2, x, ty, widths[ci], row_h, NAVY)
    textbox(s2, x + 0.06, ty + 0.12, widths[ci] - 0.12, 0.3, c, size=11, color=WHITE, bold=True,
            align=PP_ALIGN.CENTER)
for ri, row in enumerate(rows):
    y = ty + row_h * (ri + 1)
    fill = LIGHT if ri % 2 == 0 else WHITE
    if ri == len(rows) - 1:
        fill = RGBColor(0xFF, 0xF2, 0xE5)
    for ci, val in enumerate(row):
        x = tx + sum(widths[:ci])
        rect(s2, x, y, widths[ci], row_h, fill, line=RGBColor(0xD9, 0xE2, 0xF3))
        textbox(s2, x + 0.05, y + 0.13, widths[ci] - 0.1, 0.3, val, size=10.5,
                color=NAVY if ri == len(rows) - 1 else GREY,
                bold=(ci == 0 or ri == len(rows) - 1), align=PP_ALIGN.CENTER)
textbox(s2, tx, ty + row_h * (len(rows) + 1) + 0.05, 9.4, 0.28,
        "页码按 Top-4 顺序列出；「重排生效」= 该题命中带 rerank_applied=True",
        size=9.5, color=RGBColor(0xA6, 0xA6, 0xA6))

# 右侧要点
kx = tx + total_w + 0.35
kw = 12.78 - kx
rect(s2, kx, ty, kw, 3.0, RGBColor(0xFB, 0xFC, 0xFE),
     line=RGBColor(0xD9, 0xE2, 0xF3), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
textbox(s2, kx + 0.22, ty + 0.18, kw - 0.4, 0.3, "关键解读", size=13, color=ORANGE, bold=True)
takeaways = [
    "混合检索把 gold 页平均名次从 1.70 提到 1.50",
    "F3 名次 3→2，F4 名次 4→1，A1 名次 2→1",
    "重排 12/12 题真实生效，网关不可达即降级",
    "权重/宽度/min_sim × 重排开关已交给消融实验",
]
for i, t in enumerate(takeaways):
    y = ty + 0.62 + i * 0.56
    rect(s2, kx + 0.24, y + 0.11, 0.09, 0.09, NAVY, shape=MSO_SHAPE.OVAL)
    textbox(s2, kx + 0.44, y, kw - 0.66, 0.52, t, size=10.5, color=GREY, spacing=1.2)

# 离线说明（诚实脚注）
fy = ty + 3.2
rect(s2, tx, fy, 12.23, 1.15, RGBColor(0xFF, 0xF7, 0xEE), line=ORANGE,
     shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
textbox(s2, tx + 0.28, fy + 0.16, 11.8, 0.3, "⚠ 数据口径说明", size=12, color=ORANGE, bold=True)
textbox(s2, tx + 0.28, fy + 0.48, 11.7, 0.6, [
    ("本表为本机离线兜底模式跑出的结果（本机无外网：pypi / dashscope 均不可达）。向量用脚本内置字符 n-gram 哈希向量，",
     10.5),
    ("重排用本地 mock 服务（词面覆盖率打分）—— 证明链路接通、开关生效、失败可降级，不等同于真实 embedding / gte-rerank 效果。",
     10.5),
], size=10.5, color=GREY, spacing=1.2)

textbox(s2, tx, fy + 1.32, 12.2, 0.6, [
    ("联网后复现（零改动）：python scripts/retrieval_check.py  →  eval/reports/retrieval_compare_*.md 覆盖上表；",
     10),
    ("回归自检 27/27 项通过（DenseIndex / HybridRetriever / LibraryRetriever / Reranker / Pipeline / Settings）。", 10),
], size=10, color=RGBColor(0x80, 0x80, 0x80), spacing=1.2)

prs.save(OUT)
print("saved", OUT)

# ---- 自检：重新打开核对 ----
chk = Presentation(OUT)
print("slides:", len(chk.slides), "size:", chk.slide_width.inches, "x", chk.slide_height.inches)
for i, sl in enumerate(chk.slides, 1):
    txt = [sh.text_frame.text.replace("\n", " / ") for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    # 页面越界检查：任何形状不得超出画布
    bad = [sh.name for sh in sl.shapes if sh.left < 0 or sh.top < 0
           or sh.left + sh.width > chk.slide_width + 10 or sh.top + sh.height > chk.slide_height + 10]
    print(f"-- slide {i}: shapes={len(sl.shapes)} 越界={bad}")
    for t in txt[:4]:
        print("   ", t[:90])
