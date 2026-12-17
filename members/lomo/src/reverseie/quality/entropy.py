"""词袋香农熵评估(Step ②):文本复杂度度量的"以评促生"核心。

两个层次(论文贡献点:词袋使熵可计算、可设目标):
- global_entropy : 全文词级香农熵,归一化到 0-1(除以 log2 词种数)
- bag_coverage   : 字段表达命中词袋的比例(词袋把无限词汇空间限定为有限集合)
- bag_entropy    : 词袋内表达分布的熵(单样本观测用覆盖率近似,多样本可用 -Σp·log p)
- is_pass        : 达标判据(熵 ≥ H_min 且 词袋覆盖率 ≥ coverage_min)

使用:
    bags = load_bags("configs/bags/bag_store.json")
    entropy.py 不增加 LLM 调用,全部纯计算。
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*")

# 与 tools/build_expression_bags.py 的 normalize_expression 同一复数规则,
# 保证词袋表达与待测文本处于同一坐标系
_PLURAL = re.compile(r"\b(\w+?)s\b")
_ARTICLES = re.compile(r"\b(the|a|an)\s+")


def _norm_text(text: str) -> str:
    return _PLURAL.sub(
        lambda m: m.group(1)
        if len(m.group(1)) > 3 and not m.group(1).endswith(
            ("s", "u", "i", "ou", "si", "ment", "ng", "er", "al")) else m.group(0),
        text.casefold())


def _strip_articles(text: str) -> str:
    """去掉冠词(the/a/an)——概念粒度匹配:注入 "the relative humidity",
    LLM 写 "a relative humidity",二者应视为同一表达。"""
    return _ARTICLES.sub("", text)


def load_bags(path: str | Path) -> dict[str, dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"词袋文件不存在: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def global_entropy(text: str) -> float:
    """词级香农熵(0-1 归一化):H = -Σ p(w)·log2 p(w),除以 log2(词种数)。

    1.0 = 分布完全均匀(高度多样),0.0 = 全文只有一个词(极度单一)。
    """
    if not text:
        return 0.0
    tokens = TOKEN.findall(text.casefold())
    n = len(tokens)
    if n == 0:
        return 0.0
    probs = Counter(tokens)
    h = -sum((c / n) * math.log2(c / n) for c in probs.values())
    max_h = math.log2(len(probs))
    return h / max_h if max_h > 0 else 0.0


def _expr_hits(expr: str, text_norm: str) -> bool:
    """表达是否出现在文本中(词边界匹配,双方均去冠词,文本已做复数归一化)。"""
    key = _strip_articles(expr)
    return bool(re.search(r"\b" + re.escape(key) + r"\b", _strip_articles(text_norm)))


def field_entropy(field: str, bags: dict[str, dict[str, Any]]) -> float:
    """字段熵(训练集级):该字段表达分布的香农熵,归一化到 0-1。

    H_field = -Σ p(e)·log2 p(e) / log2(表达数)
    - 接近 1:表达多样且均匀(issue_date 例子,5 种各 20%)
    - 接近 0:表达单一(全部用一个,如 60%+20%+... 偏向模板化)

    概率分布来自整个训练集的词袋统计,单条文本无法得到——这就是
    "为什么需要词袋"的核心论点:词袋让字段熵可计算。
    """
    bag = bags.get(field)
    if not bag:
        return 0.0
    probs = bag.get("probs") or []
    if not probs:
        return 0.0
    h = -sum(p * math.log2(p) for p in probs if p > 0)
    max_h = math.log2(len(probs))
    return h / max_h if max_h > 0 else 0.0


def expression_of(text: str, field: str, bags: dict[str, dict[str, Any]]) -> str | None:
    """检测单条文本中该字段命中的词袋表达(返回原始表达,未命中返回 None)。

    多个表达同时命中时取最长者——最短的 "support" 是 "school support" 等
    的公共前缀,必须选最具体的表达,否则稀有表达的概率会被常见表达掩盖。
    """
    low = _norm_text(text)
    bag = bags.get(field)
    if not bag:
        return None
    hits = [e for e in bag.get("expressions", []) if _expr_hits(e, low)]
    if not hits:
        return None
    return max(hits, key=len)


def surprisal(text: str, field: str, bags: dict[str, dict[str, Any]]) -> float | None:
    """单条文本的字段表达稀有度(信息量):-log2 p(命中的表达)。

    - 表达概率 p=60% → surprisal ≈ 0.74 bit(常见表达,信息量低)
    - 表达概率 p=3%  → surprisal ≈ 5.06 bit(稀有表达,信息量大)
    - 未命中词袋 → None(词袋外表达,交给覆盖率维度评估)

    与 field_entropy 的分工:
    - field_entropy : 整个训练集 "这个字段表达丰富吗"(分布均匀度)
    - surprisal     : 这条数据 "用了多稀有的表达"(查表概率)
    """
    expr = expression_of(text, field, bags)
    if expr is None:
        return None
    bag = bags[field]
    idx = bag["expressions"].index(expr)
    p = bag["probs"][idx]
    return -math.log2(p)


def _lemma_hit(field: str, text_norm: str) -> bool:
    """核心词素词干(最后一个,长度>1)是否在文本出现——宽松覆盖:概念有表达即可。

    词干匹配覆盖动词形态变体(subscribed → 匹配 subscribe/subscribed/subscribes),
    处理 "did not subscribe to a term deposit" 这类词袋外变体。
    注意:字段概念以"值"呈现的字段(如 measurement_time 文本只有 "6:00 PM",
    occupation 只有 "blue-collar worker")词素天然不在文本,是词袋的固有边界。
    """
    terms = [t for t in field.split("_") if len(t) > 1]
    if not terms:
        return False
    core = terms[-1]
    stem = re.sub(r"(ed|ing|es|s)$", "", core)
    if len(stem) < 3:
        return bool(re.search(r"\b" + re.escape(core) + r"\b", text_norm))
    return bool(re.search(r"\b" + re.escape(stem) + r"\w*\b", text_norm))


def bag_coverage(text: str, fields: list[str], bags: dict[str, dict[str, Any]]) -> dict:
    """字段表达命中词袋的比例(严格)。

    对每个字段:文本中若出现词袋中任一表达(归一化后匹配)→ 覆盖。
    另给宽松指标 lemma_coverage:核心词素出现即算(词袋外形态变体,
    如 "did not subscribe" vs 词袋 "not subscribed",自然语言变体列不完)。
    返回:covered/uncovered 列表、两个覆盖率、字段级明细。
    """
    low = _norm_text(text)
    covered, uncovered = [], []
    lemma_miss = []
    for field in fields:
        bag = bags.get(field)
        if not bag:
            continue
        hit = any(_expr_hits(e, low) for e in bag["expressions"])
        (covered if hit else uncovered).append(field)
        if not hit and not _lemma_hit(field, low):
            lemma_miss.append(field)
    total = len(covered) + len(uncovered)
    return {
        "covered_fields": covered,
        "uncovered_fields": uncovered,
        "coverage": len(covered) / total if total else 1.0,
        "lemma_coverage": 1.0 - len(lemma_miss) / total if total else 1.0,
        "lemma_miss_fields": lemma_miss,
        "total_fields": total,
        "covered_count": len(covered),
        "uncovered_count": len(uncovered),
    }


def bag_entropy(text: str, fields: list[str], bags: dict[str, dict[str, Any]]) -> float:
    """词袋内分布熵(0-1 归一化)。

    对字段 f:文本中命中的词袋表达集合 S_f,观测分布近似均匀,
    单字段熵 = log2(|S_f|) / log2(|B_f|)(命中越多 → 表达越多样)。
    返回所有字段的平均。词袋概念:覆盖率衡量"用了词袋",这里衡量"用得多不多样"。
    """
    low = _norm_text(text)
    h_per_field = []
    for field in fields:
        bag = bags.get(field)
        if not bag:
            continue
        exprs = bag["expressions"]
        hits = [e for e in exprs if _expr_hits(e, low)]
        if not hits:
            continue
        diversity = math.log2(len(hits)) / math.log2(max(2, len(exprs)))
        h_per_field.append(diversity)
    return sum(h_per_field) / len(h_per_field) if h_per_field else 0.0


def is_pass(text: str, fields: list[str], bags: dict[str, dict[str, Any]],
            h_min: float = 0.55, coverage_min: float = 0.8) -> tuple[bool, dict]:
    """达标判据:全局熵 ≥ h_min 且 词袋覆盖率 ≥ coverage_min。

    返回 (是否达标, 明细)。阈值可配置(论文公式贡献,此处先放 placeholder)。
    """
    h = global_entropy(text)
    cov = bag_coverage(text, fields, bags)
    ok = h >= h_min and cov["coverage"] >= coverage_min
    return ok, {
        "global_entropy": round(h, 4),
        "bag_coverage": round(cov["coverage"], 4),
        "covered_fields": cov["covered_count"],
        "total_fields": cov["total_fields"],
        "passed": ok,
        "h_min": h_min,
        "coverage_min": coverage_min,
    }


def report_baseline(pairs_path: str | Path, bags_path: str | Path = "configs/bags/bag_store.json") -> dict:
    """对现有训练对跑熵基线:全局熵分布 + 词袋覆盖率分布。"""
    bags = load_bags(bags_path)
    h_list, cov_list, lemma_list = [], [], []
    uncovered_rates: Counter[str] = Counter()
    lemma_miss_rates: Counter[str] = Counter()
    field_total: Counter[str] = Counter()
    n = 0
    from reverseie.dataset.exporting import iter_task_evidence
    for pair in iter_task_evidence(pairs_path):
        text = pair.canonical_text
        fields = [g.get("canonical_field") for g in pair.gold_lineage
                  if g.get("canonical_field") in bags]
        if not text or not fields:
            continue
        n += 1
        h_list.append(global_entropy(text))
        cov = bag_coverage(text, fields, bags)
        cov_list.append(cov["coverage"])
        lemma_list.append(cov["lemma_coverage"])
        for f in cov["uncovered_fields"]:
            uncovered_rates[f] += 1
        for f in cov["lemma_miss_fields"]:
            lemma_miss_rates[f] += 1
        for f in fields:
            field_total[f] += 1
    def pct(arr, q):
        if not arr:
            return 0.0
        s = sorted(arr)
        return s[min(len(s) - 1, int(q * (len(s) - 1)))]
    print(f"样本数: {n}")
    print(f"全局熵: 均值 {sum(h_list)/len(h_list):.4f} | 中位 {pct(h_list,0.5):.4f} | p25 {pct(h_list,0.25):.4f} | p75 {pct(h_list,0.75):.4f}")
    print(f"词袋覆盖率(严格): 均值 {sum(cov_list)/len(cov_list):.4f} | 中位 {pct(cov_list,0.5):.4f} | 全覆盖占比 {sum(1 for c in cov_list if c == 1.0)/len(cov_list):.2%}")
    print(f"词素覆盖率(宽松): 均值 {sum(lemma_list)/len(lemma_list):.4f} | 全覆盖占比 {sum(1 for c in lemma_list if c == 1.0)/len(lemma_list):.2%}")
    worst = sorted(uncovered_rates, key=lambda f: -uncovered_rates[f])[:10]
    print("词袋未命中最多的字段(含词素也未命中的标记 *):")
    for f in worst:
        total_f = field_total[f]
        mark = "*" if lemma_miss_rates.get(f, 0) == total_f else ""
        print(f"  {f}{mark}: 词袋未命中 {uncovered_rates[f]}/{total_f} | 词素未命中 {lemma_miss_rates.get(f, 0)}/{total_f}")
    return {"samples": n,
            "global_entropy_mean": sum(h_list) / len(h_list),
            "bag_coverage_mean": sum(cov_list) / len(cov_list),
            "lemma_coverage_mean": sum(lemma_list) / len(lemma_list),
            "worst_fields": {f: uncovered_rates[f] for f in worst}}


# ---- ③ 以评促生的框架侧实现(TextGenerator 集成用) ----


class BagGuidedFEP:
    """假 FEP:直接返回外部注入的词袋约束,模拟 FEPSelector.select 的输出结构。"""

    mode = "bag_entropy"

    def __init__(self, guidance: list[dict]):
        self.guidance = guidance

    def select(self, source):
        return self.guidance


def sample_rare(bag: dict, rng, used: set[str]) -> str | None:
    """从词袋低概率表达中采样,避开已用过的。

    权重 = (1/p) × 词数:稀有且完整的表达优先。避免注入裸概念词
    (如 "carbon monoxide")——LLM 会把它自然扩展成 "carbon monoxide level"
    (高频),导致 cue 被高频扩展掩盖。
    """
    items = [(e, p) for e, p in zip(bag["expressions"], bag["probs"]) if e not in used]
    if not items:
        return None
    weight = lambda e, p: (1.0 / max(p, 1e-6)) * len(e.split())
    total = sum(weight(e, p) for e, p in items)
    r = rng.random() * total
    acc = 0.0
    for e, p in items:
        acc += weight(e, p)
        if r <= acc:
            return e
    return items[-1][0]


def assess_document(document, source, bags: dict, p_max: float,
                    injected: dict[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    """评估文本中各字段的表达概率(③ 以评促生的评估环节)。

    返回 (低信息量字段, 全部词袋字段明细)。低信息量 = 命中词袋且 p > p_max。
    - 词袋外表达(status=new_expression):视为新表达,不触发重抽
    - injected: {field: cue},expr 与 cue 去冠词后精确相等才算 cue 生效
      (子串判断会放行 "carbon monoxide level"(94%) 包含 cue
       "carbon monoxide"(6%) 的假达标)
    """
    text = document.canonical_text
    injected = injected or {}
    fields = sorted({k for record in source.records for k in record if not k.startswith("_")})
    low, details = [], []
    for field in fields:
        bag = bags.get(field)
        if not bag:
            continue
        expr = expression_of(text, field, bags)
        if expr is None:
            details.append({"field": field, "expression": None, "p": None,
                            "surprisal": None, "status": "new_expression"})
            continue
        probs = dict(zip(bag["expressions"], bag["probs"]))
        p = probs[expr]
        s = -math.log2(p) if p > 0 else None
        entry = {"field": field, "expression": expr, "p": p,
                 "surprisal": round(s, 3) if s else None, "status": "ok"}
        cue = injected.get(field)
        if cue and _strip_articles(expr) == _strip_articles(cue):
            entry["status"] = "cue_used"
            entry["cue"] = cue
            details.append(entry)
            continue
        details.append(entry)
        if p > p_max:
            low.append(entry)
    return low, details


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/uci_live/final/train_pairs.jsonl")
    ap.add_argument("--bags", default="configs/bags/bag_store.json")
    ap.add_argument("--text", help="对单条文本算熵(演示用)")
    args = ap.parse_args()
    if args.text:
        bags = load_bags(args.bags)
        h = global_entropy(args.text)
        print(f"全局熵: {h:.4f}")
        print(f"达标(阈值0.55): {'是' if h >= 0.55 else '否'}")
    else:
        report_baseline(args.pairs, args.bags)
