"""词袋构建(Step ①):从已有训练对按字段统计表层表达,输出 bag_store.json。

数据驱动、零 LLM 调用。对每条 gold_lineage:
- evidence 若已含字段词素(如 "benzene concentration of 11.9"),直接作为表达
- 否则在 canonical_text 中定位 evidence span,在周围提取字段词素短语
  (如 "carbon monoxide level",即 canonical_field= carbon_monoxide 的词素
   在文本中的自然语言表达)

输出:
  configs/bags/bag_store.json
    { field: { pool_id, expressions: [e1, e2, ...], total_occurrences, observed_count } }
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# 字段词素后可以跟的名词/形容词(表达的一部分,如 "level", "concentration")
_NOUN_SUFFIX = re.compile(r"^(level|concentration|reading|value|amount|rate|status|date|time|"
                          r"count|number|pressure|temperature|speed|volume|size|weight|mass|"
                          r"duration|frequency|ratio|score|grade|income|balance|bottle|price|"
                          r"fee|type|category|class|method|location|area|height|depth|color|"
                          r"origin|quality|variety|alcohol|acidity|sugar|density|ph)$",
                          re.IGNORECASE)
# 只保留真正的冠词/限定词/形容词。动词(reported/recorded/measured...)绝不能进,
# 否则 "recorded a carbon monoxide level" 整句片段会被当成"表达"污染词袋。
_ADJ_PREFIX = re.compile(r"^(the|a|an|this|that|these|those|its|their|our|his|her|my|your|"
                         r"current|previous|present|latest|final|initial|average|annual|"
                         r"monthly|daily|weekly|total|mean|maximum|minimum|first|second|"
                         r"last|next|original|nominal|standard|raw|cleaned|overall|"
                         r"relative|ambient|overall)$",
                         re.IGNORECASE)

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")       # 子串匹配(用于剔除含数值的表达)
_NUMBER_FULL = re.compile(r"^-?\d[\d,]*(?:\.\d+)?$")


def normalize_expression(expr: str) -> str:
    """归一化:小写、去冠词、去复数、数字占位,用于跨 pair 去重。

    去冠词必须与匹配侧(entropy.py 的 _strip_articles)一致,否则
    "a carbon monoxide level"(89%) 会被 "the carbon monoxide level"(5%)
    以最长匹配掩盖,概率统计错位。
    """
    e = expr.casefold().strip()
    e = re.sub(r"\s+", " ", e)
    e = re.sub(r"\b(the|a|an)\s+", "", e)           # 去冠词 → 概念粒度合并
    # 去复数:只对规则的 -s 结尾去(s 前是元音/常见辅音),词尾本身是
    # s/ss/us/is/ous/sis 或长词(ment 等)不去,避免误伤 diagnosis/previous
    e = re.sub(r"\b(\w+?)s\b", lambda m: m.group(1)
               if len(m.group(1)) > 3 and not m.group(1).endswith(
                   ("s", "u", "i", "ou", "si", "ment", "ng", "er", "al")) else m.group(0), e)
    e = _NUMBER.sub("#", e)                        # 数字 → #
    return e


def _has_number(expr: str) -> bool:
    return bool(_NUMBER.search(expr))


def _clean_expr(expr: str) -> str | None:
    """过滤:含数值的实例表达、过长片段、纯符号。返回 None 表示丢弃。"""
    if not expr or len(expr.split()) > 6:
        return None
    if _has_number(expr):
        return None
    if not re.search(r"[a-z]", expr):
        return None
    return normalize_expression(expr)


def extract_field_phrase(text: str, field_terms: list[str]) -> list[str]:
    """在文本中找出字段词素的自然语言短语表达。

    以"核心词素"(最后一个,语义最具体,如 subscribed / angina / oxides)为锚:
    - 其他词素在 ±4 词窗口内任意顺序出现都算(处理 "subscribed to a term deposit"
      与字段名 term_deposit_subscribed 顺序相反的情况)
    - 部分词素出现在文本中即可(处理 exercise_angina 文本只写 "angina")
    - 单字符词素(单位,如 temperature_c 的 "c")不参与,避免 "temperature c" 垃圾表达
    """
    field_terms = [t for t in field_terms if len(t) > 1]
    if not field_terms:
        return []
    low = text.casefold()
    tokens = list(_TOKEN.finditer(low))
    positions = defaultdict(list)
    for idx, m in enumerate(tokens):
        g = m.group()
        for term in field_terms:
            if g == term:
                positions[term].append(idx)
    core = field_terms[-1]
    if not positions.get(core):
        return []
    phrases, seen = [], set()
    for core_pos in positions[core]:
        seq = {core_pos}
        for term in field_terms[:-1]:
            nearby = [i for i in positions.get(term, []) if abs(i - core_pos) <= 4]
            if nearby:
                seq.add(min(nearby, key=lambda i: abs(i - core_pos)))
        span = sorted(seq)
        if span[-1] - span[0] > 6:
            continue
        start, end = span[0], span[-1]
        prefix = []
        i = start - 1
        while i >= 0 and len(prefix) < 2 and _ADJ_PREFIX.match(tokens[i].group()):
            prefix.append(i)
            i -= 1
        suffix = []
        j = end + 1
        while j < len(tokens) and len(suffix) < 2 and _NOUN_SUFFIX.match(tokens[j].group()):
            suffix.append(j)
            j += 1
        kept = sorted(prefix + list(range(start, end + 1)) + suffix)
        phrase = " ".join(tokens[k].group() for k in kept)
        if phrase and len(kept) <= 7 and phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
    return phrases


def build_bags(files: list[Path]) -> dict:
    """扫描训练对,按字段统计表达。返回 {field: Counter(expr)}"""
    field_counter: dict[str, Counter] = defaultdict(Counter)
    total_pairs = 0
    for path in files:
        if not path.exists():
            print(f"  [跳过] {path} 不存在")
            continue
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            pair = json.loads(line)
            total_pairs += 1
            text = pair.get("canonical_text", "")
            lineage = pair.get("gold_lineage") or []
            if not lineage:
                # messages 格式 / 无 lineage:从 gold_answer rows[0] 解析
                ga = pair.get("gold_answer")
                if isinstance(ga, dict) and isinstance(ga.get("rows"), list) and ga["rows"]:
                    lineage = [{"canonical_field": k, "value": v, "evidence": str(v)}
                               for k, v in ga["rows"][0].items() if not k.startswith("_")]
            for item in lineage:
                field = item.get("canonical_field")
                if not field:
                    continue
                evidence = str(item.get("evidence", ""))
                value = item.get("value")
                terms = [t for t in field.split("_") if t]
                # 1) evidence 已含词素且不含数值 → 直接用 evidence 作为表达
                low_ev = evidence.casefold()
                if all(t in low_ev for t in terms) and len(evidence.split()) <= 6 \
                        and not _has_number(evidence):
                    expr = _clean_expr(evidence)
                    if expr:
                        field_counter[field][expr] += 1
                    continue
                # 2) 否则在文本中找词素短语
                for phrase in extract_field_phrase(text, terms):
                    expr = _clean_expr(phrase)
                    if expr:
                        field_counter[field][expr] += 1
    return field_counter, total_pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=[
        "data/uci_live/final/train_pairs.jsonl",
        "data/uci_live/final/competition_pairs.jsonl",
        "data/uci_live_ext/final/train_pairs.jsonl",
        "data/uci_live_ext/final/competition_pairs.jsonl",
        "data/training_multi/multi_pairs.jsonl",
        "data/training_new_multi/multi_pairs.jsonl",
        "data/training_new_multi/competition_pairs.jsonl",
    ])
    ap.add_argument("--min_occurrences", type=int, default=1,
                    help="表达至少出现次数才入袋(过滤偶发噪声)")
    ap.add_argument("--output", default="configs/bags/bag_store.json")
    args = ap.parse_args()

    files = [REPO / p for p in args.inputs]
    print(f"扫描 {len(files)} 个文件 ...")
    field_counter, total_pairs = build_bags(files)
    print(f"共扫描 {total_pairs} 条训练对")

    bags = {}
    total_expr = 0
    for field in sorted(field_counter):
        counter = field_counter[field]
        kept = [(e, c) for e, c in counter.most_common() if c >= args.min_occurrences]
        if not kept:
            continue
        total = sum(c for _, c in kept)
        bags[field] = {
            "pool_id": f"bag_{field}",
            "expressions": [e for e, _ in kept],
            "counts": [c for _, c in kept],          # 表达级出现次数(概率来源)
            "probs": [c / total for _, c in kept],   # 表达级概率分布
            "observed_count": len(kept),
            "total_occurrences": total,
        }
        total_expr += len(kept)

    out = REPO / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bags, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n词袋构建完成 → {out}")
    print(f"字段数: {len(bags)} | 总表达数: {total_expr}")
    print("\nTop 15 字段的表达多样性:")
    for field in sorted(bags, key=lambda f: -bags[f]["observed_count"])[:15]:
        b = bags[field]
        print(f"  {field}: {b['observed_count']} 种表达 | {b['total_occurrences']} 次 | 例: {b['expressions'][:3]}")


if __name__ == "__main__":
    main()
