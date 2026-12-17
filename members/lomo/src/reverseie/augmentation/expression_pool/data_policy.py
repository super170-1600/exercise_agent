from dataclasses import dataclass

ROLES={"TRAINING_SOURCE","VALIDATION_SOURCE","HELD_OUT_TEST","EXTERNAL_SOURCE","UNKNOWN"}

@dataclass
class ExperimentDataPolicy:
    allowed_benchmark_roles: tuple[str,...] = ("TRAINING_SOURCE",)

    def role_for_split(self,split):
        return {"train_direct":"TRAINING_SOURCE","train_cot":"TRAINING_SOURCE","train":"TRAINING_SOURCE","test":"HELD_OUT_TEST"}.get(split,"UNKNOWN")

    def apply(self,expression,ancestors=()):
        expression.benchmark_role=self.role_for_split(expression.dataset_split)
        if expression.benchmark_role=="HELD_OUT_TEST": expression.eligible_for_training=False;expression.eligibility_reason="HELD_OUT_TEST_FORBIDDEN"
        elif any(getattr(x,"benchmark_role","UNKNOWN")=="HELD_OUT_TEST" for x in ancestors): expression.eligible_for_training=False;expression.eligibility_reason="DERIVED_FROM_HELD_OUT_TEST"
        elif expression.source_type=="llm_generated" and not ancestors: expression.eligible_for_training=False;expression.eligibility_reason="UNKNOWN_LINEAGE"
        elif expression.benchmark_role in self.allowed_benchmark_roles or (expression.source_type in {"canonical","llm_generated"} and ancestors): expression.eligible_for_training=True;expression.eligibility_reason="ALLOWED_TRAINING_LINEAGE"
        else: expression.eligible_for_training=False;expression.eligibility_reason="BENCHMARK_ROLE_NOT_ALLOWED"
        return expression

    def is_allowed_for_pool_build(self,record): return self.role_for_split(record.dataset_split) in self.allowed_benchmark_roles
    def is_allowed_for_training(self,expression): return bool(expression.eligible_for_training)

def trace_expression_ancestry(expression_id,index):
    seen=set();out=[]
    def visit(eid):
        if eid in seen or eid not in index:return
        seen.add(eid);row=index[eid];out.append(row)
        for parent in getattr(row,"ancestor_expression_ids",[]):visit(parent)
    visit(expression_id);return out

def has_forbidden_ancestor(expression_id,index):
    return any(x.benchmark_role=="HELD_OUT_TEST" for x in trace_expression_ancestry(expression_id,index))

def validate_expression_pool_for_training(pool):
    errors=[];index={x.expression_id:x for p in pool.values() for x in p.expressions if x.expression_id}
    for p in pool.values():
        for x in p.expressions:
            if not x.eligible_for_training:errors.append(f"INELIGIBLE:{x.expression_id}")
            if x.benchmark_role=="HELD_OUT_TEST":errors.append(f"HELD_OUT_TEST:{x.expression_id}")
            if x.expression_id and has_forbidden_ancestor(x.expression_id,index):errors.append(f"FORBIDDEN_ANCESTOR:{x.expression_id}")
            if x.source_type=="llm_generated" and (not x.ancestor_expression_ids or not x.ancestor_benchmark_roles):errors.append(f"UNKNOWN_LINEAGE:{x.expression_id}")
            if x.source_type=="llm_generated" and any(r not in {"TRAINING_SOURCE"} for r in x.ancestor_benchmark_roles):errors.append(f"FORBIDDEN_ANCESTOR_ROLE:{x.expression_id}")
            if x.source_type=="llm_generated" and any(s not in {"train","train_direct","train_cot"} for s in x.ancestor_dataset_splits):errors.append(f"FORBIDDEN_ANCESTOR_SPLIT:{x.expression_id}")
            if x.status!="ACCEPTED":errors.append(f"NOT_ACCEPTED:{x.expression_id}")
    if errors:raise ValueError("EXPRESSION_POOL_TRAINING_VALIDATION_FAILED:"+",".join(errors))
    return True
