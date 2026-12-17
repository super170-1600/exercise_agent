from collections import Counter, defaultdict
from typing import Any

DIFFICULTIES = ("easy", "medium", "hard", "adversarial")


class CalibrationReport:
    def __init__(self):
        self.total = 0
        self.margin_sum = 0.0
        self.difficulties = Counter()
        self.groups = {"error_type": defaultdict(self._group),
                       "strategy": defaultdict(self._group)}

    @staticmethod
    def _group():
        return {"count": 0, "margin_sum": 0.0, "difficulty_counts": Counter()}

    def add(self, row: dict[str, Any]) -> None:
        self.total += 1
        self.margin_sum += row["margin"]
        self.difficulties[row["difficulty"]] += 1
        for key, groups in self.groups.items():
            group = groups[row[key]]
            group["count"] += 1
            group["margin_sum"] += row["margin"]
            group["difficulty_counts"][row["difficulty"]] += 1

    def to_dict(self) -> dict[str, Any]:
        report = {
            "total_negatives": self.total,
            "difficulty_distribution": {key: self.difficulties[key] for key in DIFFICULTIES},
            "average_margin": self.margin_sum / self.total if self.total else None,
        }
        for key, groups in self.groups.items():
            report[key + "_counts"] = {name: group["count"] for name, group in groups.items()}
            report["by_" + key] = {
                name: {
                    "count": group["count"],
                    "average_margin": group["margin_sum"] / group["count"],
                    "hard_ratio": group["difficulty_counts"]["hard"] / group["count"],
                    "adversarial_ratio": group["difficulty_counts"]["adversarial"] / group["count"],
                    "difficulty_distribution": {d: group["difficulty_counts"][d] for d in DIFFICULTIES},
                }
                for name, group in groups.items()
            }
        return report
