from collections import Counter

from .core import InformationMetric

class MetricRegistry:
    def __init__(self): self._metrics = {}
    def register(self, name, calculator): self._metrics[name] = calculator
    def calculate(self, name, trace):
        try: return self._metrics[name](trace)
        except Exception as exc:
            return InformationMetric(name, trace.stage, available=False, unavailable_reason=f"CALCULATION_FAILED:{type(exc).__name__}")

class DatasetInformationAggregator:
    def aggregate(self, traces):
        rows=list(traces)
        return {"scope":"dataset","sample_trace_count":len({x.trace_id for x in rows}),"stage_counts":dict(Counter(x.stage for x in rows)),"status_counts":dict(Counter(x.status for x in rows)),"anomaly_counts":dict(Counter(code for x in rows for code in x.anomalies)),"information_metrics":[],"note":"Dataset probability distributions and formulas are intentionally not defined."}
