import re

def classify_expression(text, canonical=None):
    value=text.strip()
    if canonical and value.casefold()==canonical.casefold(): return "canonical"
    words=re.findall(r"[\w'-]+",value)
    if len(words)<=2 and not re.search(r"\b(where|when|whether|how|which|who|what)\b",value,re.I): return "alias"
    if len(words)<=5 and not re.search(r"\b(where|when|whether|how|which|who|what)\b",value,re.I): return "phrase"
    return "description"
