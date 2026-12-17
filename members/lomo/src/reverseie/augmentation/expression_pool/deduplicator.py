import re

from .filters import surface_key

def cluster_candidates(field,candidates):
    groups={}
    for candidate in candidates:
        tokens=[x for x in re.findall(r"\w+",candidate.expression.casefold()) if x not in {"the","a","an","of","in","where","which","what"}]
        key=" ".join(sorted(tokens)) or surface_key(candidate.expression)
        groups.setdefault(key,[]).append(candidate)
    for index,members in enumerate(groups.values(),1):
        cluster_id=f"{field}_cluster_{index:02d}"
        representative=min(members,key=lambda x:(len(x.expression),x.expression.casefold())).expression
        for member in members: member.cluster_id=cluster_id
        yield {"cluster_id":cluster_id,"members":[x.expression for x in members],"representative":representative}
