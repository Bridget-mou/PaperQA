"""离线兜底桩件：jieba（环境缺包时用）。

按中文连续段切词（不做词表统计），语义上足以让 tokenize 产出中文 token。
"""
import re


def cut(text, cut_all=False):
    for seg in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+|\S", text):
        if re.fullmatch(r"[\u4e00-\u9fff]+", seg) and len(seg) > 2:
            # 中文段按 2 字切（近似 jieba 的搜索粒度）
            for i in range(0, len(seg), 2):
                yield seg[i : i + 2]
        else:
            yield seg


def lcut(text, cut_all=False):
    return list(cut(text, cut_all))
