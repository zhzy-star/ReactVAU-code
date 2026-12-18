"""Select parameters using validation call rates only. Never pick a seed."""

from collections import defaultdict
from statistics import mean, pstdev


def lock_settings(validation, budgets):
    rates = defaultdict(lambda: defaultdict(list))
    for row in validation:
        if row["kind"] not in ("full", "fast", "first"):
            rates[row["kind"]][row["setting"]].append(row["slow_rate"])
    locks = []
    for budget in budgets:
        for kind, candidates in rates.items():
            feasible = [(mean(values), setting) for setting, values in candidates.items()
                        if mean(values) <= budget]
            rate, setting = max(feasible, default=(None, None))
            locks.append(dict(budget=budget, kind=kind, setting=setting, validation_rate=rate))
    return locks


def budget_results(locks, test):
    rows = defaultdict(list)
    for row in test:
        rows[row["kind"], row["setting"]].append(row)
    result = []
    for lock in locks:
        samples = rows[lock["kind"], lock["setting"]]
        if lock["setting"] is not None and not samples:
            raise ValueError(f"missing held-out evaluation for {lock}")
        record = dict(lock, runs=len(samples))
        for field in ("slow_rate", "online_auc", "online_ap", "event_recall", "short_recall",
                      "long_recall", "mean_delay_s", "false_alarm_rate", "new_fn", "new_fp"):
            values = [r[field] for r in samples if r[field] is not None]
            record[field] = mean(values) if values else None
            if field in ("slow_rate", "online_auc", "online_ap"):
                record[field + "_std"] = pstdev(values) if values else None
        result.append(record)
    return result
