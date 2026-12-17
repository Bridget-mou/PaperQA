"""离线兜底桩件：把 pymupdf 这个导入名指向本机已装的 fitz（PyMuPDF 1.23.9 只提供 fitz）。"""
import sys

import fitz

sys.modules[__name__] = fitz
