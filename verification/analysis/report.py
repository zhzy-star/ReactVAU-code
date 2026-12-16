"""Write readable results and the underlying measurements side by side."""

import csv
import json

from .diagnostics import CASE_FIELDS, PAIR_FIELDS, RUN_FIELDS


def _percent(value):
    return "—" if value is None else f"{value:.3%}"


def _markdown(stats, rows, plots):
    run = stats["runs"]
    lines = [
        f"# {stats['dataset']} · Slow 重复验证分析",
        "",
        f"共 {stats['num_videos']:,} 个视频，{stats['total_queries']:,} 次查询。"
        f"原始 Slow 调用 {run['triggers']:,} 次，分为 {run['count']:,} 段。"
        f"其中 {_percent(run['repeat_fraction'])} 的调用位于段首之后，"
        "实际能否跳过需要结合回放精度判断。",
        "",
        "## 连续触发与 Slow 评分",
        "",
    ]
    if run["count"]:
        lines.extend([
            f"每段平均 {run['mean']:.2f} 次，中位数 {run['median']:g}，"
            f"P90 为 {run['p90']:g}，P95 为 {run['p95']:g}，最长 {run['max']} 次。",
            "",
            "按触发次数加权，" + "，".join(
                f"长度 ≥ {k} 的段覆盖 {_percent(v)}" for k, v in run["coverage_ge"].items()) + "。",
            "",
        ])
    lines.extend([
        "| 参照 | 比较数 | 差值 < 0.01 | < 0.05 | < 0.1 | < 0.2 | 判断一致率 | 翻转率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, label in (("prev", "上一次"), ("first", "本段首次")):
        s = stats["stability"][key]
        values = [_percent(v) for v in s["fraction_lt"].values()]
        lines.append(f"| {label} | {s['count']} | " + " | ".join(values)
                     + f" | {_percent(s['agreement_fraction'])} | {_percent(s['flip_fraction'])} |")
    lines.extend([
        "", "## 重复误报与异常验证", "",
        f"仅统计原始触发位置，按 Slow ≥ {stats['slow_threshold']:g} 判异常，"
        "标签取本组最后一个采样帧。连续同类的第二次起计为重复。",
        "",
        "| Slow 与查询标签 | 次数 | 占全部触发 | 同类连续段 | 重复次数 | 类内重复率 | 最长连续 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key, label in zip("ABCD", ("确认异常", "否定误报", "误报", "漏判")):
        c = stats["cases"][key]
        lines.append(f"| {key} · {label} | {c['count']} | {_percent(c['fraction'])} | "
                     f"{c['streaks']} | {c['repeats']} | {_percent(c['repeat_fraction'])} | {c['max_streak']} |")
    lines.extend([
        "", "## 离线回放", "",
        "全局帧级指标。调用率以全部查询为分母，节省比例以原始调用数为分母。"
        "新增漏判统计复用把原本正确的 Slow 阳性判断改成阴性的次数。"
        "回放只估计调用量，端到端耗时需实测。",
        "",
        "| 策略 | 调用数 | 调用率 | 节省比例 | Raw AUC | Online AUC | Δ AUC (pp) | Raw AP | Online AP | 新增漏判 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        lines.append(f"| {r['policy']} | {r['calls']} | {_percent(r['slow_rate'])} | "
                     f"{_percent(r['call_reduction'])} | {_percent(r['raw_auc'])} | "
                     f"{_percent(r['online_auc'])} | {r['delta_online_auc_pp']:+.3f} | "
                     f"{_percent(r['raw_ap'])} | {_percent(r['online_ap'])} | "
                     f"{r['reuse_new_fn'] if r['reused'] else '—'} |")
    if plots:
        for title, name in (("连续触发", "run_lengths"), ("Slow 稳定性", "slow_stability"),
                            ("调用率和检测性能", "tradeoff")):
            lines.extend(["", f"![{title}]({name}.png)"])
    return "\n".join(lines) + "\n"


def write_report(output, stats, runs, pairs, cases, rows, plots):
    if plots:
        from .plots import plot_all
        plot_all(output, runs, pairs, rows)
    for name, fields, records in (("runs", RUN_FIELDS, runs), ("stability", PAIR_FIELDS, pairs),
                                  ("cases", CASE_FIELDS, cases), ("replay", list(rows[0]), rows)):
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    (output / "analysis.json").write_text(
        json.dumps({**stats, "replay": rows}, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    (output / "report.md").write_text(_markdown(stats, rows, plots), encoding="utf-8")
