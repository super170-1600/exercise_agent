import re
import unicodedata

from reverseie.quality.validator import has_mojibake

def surface_key(text):
    normalized=unicodedata.normalize("NFKC",text).casefold().strip()
    return re.sub(r"[^\w]+","",normalized)

def rule_filter(candidate, max_words=16, max_characters=140):
    text=candidate.expression.strip()
    if not text: return False,"EMPTY"
    if not re.search(r"\w",text): return False,"PURE_PUNCTUATION"
    if has_mojibake(text): return False,"MOJIBAKE"
    if len(text)>max_characters or len(text.split())>max_words: return False,"TOO_LONG"
    if len(re.split(r"[.!?。！？]",text))>2: return False,"PARAGRAPH_LIKE"
    return True,None

def exact_deduplicate(candidates):
    seen=set();output=[];duplicates=[]
    for candidate in candidates:
        key=(candidate.field,surface_key(candidate.expression))
        if key in seen: duplicates.append(candidate);continue
        seen.add(key);output.append(candidate)
    return output,duplicates
