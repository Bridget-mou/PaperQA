"""离线兜底桩件：rank_bm25（环境缺包且无外网时用于跑通验证，不进项目目录）。

按官方 rank_bm25.BM25Okapi 的公式与「负 IDF 用 epsilon × 平均 IDF 替换」策略实现，
使分数口径与官方一致（否则高频词会给负分，导致「BM25 无正分命中」的假象）。
"""
import math
from collections import Counter


class BM25Okapi:
    def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.doc_freqs = [Counter(doc) for doc in corpus]
        self.corpus_size = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_len) / self.corpus_size) if self.corpus_size else 0.0
        self._init_idf()

    def _init_idf(self):
        df = Counter()
        for freq in self.doc_freqs:
            for w in freq:
                df[w] += 1
        idf = {
            w: math.log(self.corpus_size - n + 0.5) - math.log(n + 0.5)
            for w, n in df.items()
        }
        average_idf = sum(idf.values()) / len(idf) if idf else 0.0
        eps = self.epsilon * average_idf
        self.idf = {w: (eps if v < 0 else v) for w, v in idf.items()}

    def get_scores(self, query):
        scores = []
        for i, freq in enumerate(self.doc_freqs):
            score = 0.0
            for w in query:
                f = freq.get(w, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * (self.doc_len[i] / (self.avgdl or 1.0)))
                score += self.idf.get(w, 0.0) * (f * (self.k1 + 1)) / (denom or 1.0)
            scores.append(score)
        return scores
