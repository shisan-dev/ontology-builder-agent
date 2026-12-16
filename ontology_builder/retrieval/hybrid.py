"""双路混合检索引擎：Okapi BM25 词法召回 + 带缓存的 Embedding 语义召回 + RRF 倒数排名融合。

【零基础总览：什么是“混合检索”？为什么比单一检索强？】
假设 SOP 里写着“未发货订单可申请退单”，用户搜“怎么取消订单”：
- 第 1 路（BM25 关键词检索）：擅长精准字面匹配（比如专有名词 `orderId`、`VIP`），但不太懂“退单 ≈ 取消”；
- 第 2 路（Embedding 向量检索）：把每句话变成一串数字向量，用“余弦相似度”算语义远近，懂“退单 ≈ 取消”，但偶尔漏掉精确字段名；
- 融合（RRF 倒数排名融合）：两路各自排出名次，按 `1 / (60 + 名次)` 加权求和！两边都排靠前的段落一定拿第一，兼顾精准度和语义理解；
- 兜底降级：如果没网或没配向量接口，自动退化成纯 BM25，程序照样丝滑运行不报错。
"""
from __future__ import annotations

import hashlib          # 哈希工具：把长文本压缩成固定 64 位指纹，用来做内存缓存的 key（仅用于检索提速缓存）
import json
import math             # 数学工具：log（对数）、sqrt（开平方）
import re               # 正则表达式工具：按规则从文本里提取英文单词和中文汉字
import urllib.request   # Python 标准库自带的 HTTP 请求工具（无需额外装 requests）
from dataclasses import dataclass
from typing import Any, Callable


# 【语法小课堂：`@dataclass(frozen=True)`】
# 加了 `frozen=True`（冻结）表示这个对象创建后就“只读不可修改”，
# 如果有人误写 `seg.content = "乱改"`，Python 会直接报错保护数据不被篡改。
@dataclass(frozen=True)
class Segment:
    """切分后的单条 SOP 原文段落（如 S1、S2）。"""

    segment_id: str
    content: str
    source: str = "sop"

    def to_dict(self) -> dict[str, Any]:
        return {"segmentId": self.segment_id, "content": self.content, "source": self.source}


# 正则表达式解释：
# `[A-Za-z0-9_]+` 匹配连续的英文/数字/下划线（比如 "order_id"）；
# `|` 表示“或者”；
# `[\u4e00-\u9fff]` 匹配任意一个常用中文汉字（Unicode 汉字区间）。
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")

# 进程级内存字典缓存：算过一次 Embedding 的句子直接存这里，下次再搜同一句话 0 毫秒命中、不重复花钱调 API
_EMBED_CACHE: dict[str, list[float]] = {}


def tokenize(text: str) -> list[str]:
    """中英双语零依赖分词器：英文拆词 + 中文拆单字 + 中文拆相邻双字（bigram）。

    举个直观例子：
    输入 "Order取消订单"：
    1) 正则提取 -> ["order", "取", "消", "订", "单"]
    2) 拼出中文相邻两字 -> ["取消", "消订", "订单"]
    3) 合并返回 -> ["order", "取", "消", "订", "单", "取消", "消订", "订单"]
    这样不用装任何第三方中文分词库，也能精准命中中文词语！
    """
    raw = _TOKEN_RE.findall((text or "").lower())
    out = list(raw)
    zh_chars = [t for t in raw if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
    # `range(len(zh_chars) - 1)` 遍历到倒数第二个字，把第 i 个字和第 i+1 个字拼成双字词
    for i in range(len(zh_chars) - 1):
        out.append(zh_chars[i] + zh_chars[i + 1])
    return out


class BM25Index:
    """手写经典 Okapi BM25 词法打分引擎（Elasticsearch / Lucene 底层也是这个公式）。"""

    def __init__(self, segments: list[Segment], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.segments = list(segments)
        self.k1 = k1  # 控制词频饱和度：一个词在同一段里出现 100 次，不会比出现 5 次高 20 倍
        self.b = b    # 控制段落长度惩罚：越长的段落天然词多，适当扣一点长度分保证公平
        self.doc_tokens: list[list[str]] = [tokenize(s.content) for s in self.segments]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        # 平均段落长度（防除以 0：空列表时默认 1.0）
        self.avg_dl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.df: dict[str, int] = {}        # DF（文档频率）：记录每个词一共在几篇段落里出现过（越稀有权重越高）
        self.tf: list[dict[str, int]] = []  # TF（词频）：记录每篇段落里每个词出现了几次

        for toks in self.doc_tokens:
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                self.df[t] = self.df.get(t, 0) + 1

    def search(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        """对每篇段落算 BM25 相关度得分，返回前 `top_k` 个 `(段落下标, 得分)`。"""
        if not self.segments:
            return []
        q_toks = tokenize(query)
        n = len(self.segments)
        scores: list[tuple[int, float]] = []
        for idx in range(n):
            dl = self.doc_lens[idx] or 1
            counts = self.tf[idx]
            score = 0.0
            for qt in q_toks:
                tf = counts.get(qt, 0)
                if tf == 0:
                    continue
                df = self.df.get(qt, 0)
                # IDF（逆文档频率）：越稀有的词（df 越小），idf 越大，说明这个词越关键！
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * (tf * (self.k1 + 1.0) / denom)
            if score > 0:
                scores.append((idx, score))
        # 【语法小课堂：`lambda x: x[1]` 匿名小函数】
        # `scores` 里每个元素是 `(段落下标, 得分)`，例如 `(2, 4.85)`。
        # `key=lambda x: x[1]` 告诉 sort()：“按元组第 2 个元素（得分）排序”，`reverse=True` 表示从高到低排！
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def _cosine(a: list[float], b: list[float]) -> float:
    """计算两个数字向量的余弦相似度（夹角越小越接近 1.0，完全无关接近 0.0）。

    `zip(a, b)` 像拉链一样把两个列表一一配对：
    例如 `zip([1, 2], [3, 4])` 会依次吐出 `(1, 3)` 和 `(2, 4)`。
    """
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def make_openai_embedder(
    *,
    api_key: str,
    base_url: str,
    model: str = "text-embedding-v3",
    timeout: float = 8.0,
) -> Callable[[list[str]], list[list[float]]]:
    """闭包工厂：生成一个带内存缓存、屏蔽系统代理的批量向量计算函数。"""
    clean_base = base_url.rstrip("/")  # 去掉网址末尾多余的斜杠 "/"

    def _embed(texts: list[str]) -> list[list[float]]:
        # 先预占一个和 texts 等长的列表，比如 `[None, None, None]`
        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        # 第 1 步：查缓存，命中直接填进去；没命中的记下来准备批量调一次 API
        for i, t in enumerate(texts):
            ck = hashlib.sha256(f"{clean_base}:{model}:{t}".encode("utf-8")).hexdigest()
            if ck in _EMBED_CACHE:
                results[i] = _EMBED_CACHE[ck]
            else:
                missing_indices.append(i)
                missing_texts.append(t)

        # 第 2 步：只把缓存没命中的文本打包发一次 POST 请求
        if missing_texts:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            payload = json.dumps({"model": model, "input": missing_texts}, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                clean_base + "/embeddings",
                data=payload,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=timeout) as resp:
                data = json.load(resp)
            items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
            for idx_pos, item in zip(missing_indices, items):
                vec = item["embedding"]
                ck = hashlib.sha256(f"{clean_base}:{model}:{texts[idx_pos]}".encode("utf-8")).hexdigest()
                _EMBED_CACHE[ck] = vec
                results[idx_pos] = vec

        return [r or [] for r in results]

    return _embed


class HybridSegmentRetriever:
    """混合检索器：把 BM25 词法排名和 Embedding 向量排名用 RRF 公式融合。"""

    def __init__(
        self,
        segments: list[Segment],
        *,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        rrf_k: int = 60,  # RRF 经典平滑常数（论文推荐值 60）
    ) -> None:
        self.segments = list(segments)
        self.bm25 = BM25Index(self.segments)
        self.embed_fn = embed_fn
        self.rrf_k = rrf_k
        self._vectors: list[list[float]] | None = None
        self.mode: str = "bm25_only"

        # 尝试预先算好所有段落的向量；如果断网/超时就静默降级为 bm25_fallback，绝不报错
        if self.embed_fn is not None and self.segments:
            try:
                vecs = self.embed_fn([s.content[:1000] for s in self.segments])
                if len(vecs) == len(self.segments) and all(bool(v) for v in vecs):
                    self._vectors = vecs
                    self.mode = "hybrid_bm25_embedding_rrf"
            except Exception:
                self._vectors = None
                self.mode = "bm25_fallback"

    def retrieve(self, query: str, *, top_k: int = 6) -> dict[str, Any]:
        """双路召回 + RRF 融合排序，返回最相关的 `top_k` 条 SOP 段落。"""
        if not self.segments:
            return {"mode": self.mode, "results": []}

        # 第 1 路：BM25 词法召回，按名次 `rank`（从 1 开始数）累加 RRF 分数 `1 / (60 + rank)`
        bm25_ranked = self.bm25.search(query, top_k=max(top_k * 2, 12))
        rrf_scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        # 第 2 路：Embedding 语义向量召回，同样按名次累加 `1 / (60 + rank)`
        used_embedding = False
        if self._vectors is not None and self.embed_fn is not None:
            try:
                q_vec = self.embed_fn([query])[0]
                if q_vec:
                    vec_ranked = sorted(
                        ((i, _cosine(q_vec, v)) for i, v in enumerate(self._vectors)),
                        key=lambda x: x[1],
                        reverse=True,
                    )[: max(top_k * 2, 12)]
                    for rank, (idx, sim) in enumerate(vec_ranked, start=1):
                        if sim > 0:
                            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
                    used_embedding = True
            except Exception:
                used_embedding = False

        # 如果两路都没命中（比如搜了个完全生僻词），兜底返回前 top_k 条段落，避免返回空列表
        if not rrf_scores:
            chosen = [(i, 0.0) for i in range(min(top_k, len(self.segments)))]
        else:
            chosen = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return {
            "mode": "hybrid_bm25_embedding_rrf" if used_embedding else self.mode,
            "results": [
                {
                    # `{**旧字典, "新键": 新值}`：字典解包合并语法，把原段落字段全铺开，再加一个 rrfScore 字段
                    **self.segments[idx].to_dict(),
                    "rrfScore": round(score, 5),
                }
                for idx, score in chosen
            ],
        }
