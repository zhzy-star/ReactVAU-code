"""Tabulate diagnostic sweeps separately from budget-locked test results."""

import csv
import json


def _percent(value):
    return "—" if value is None else f"{value:.3%}"


def _plot(output, lags, ranking, layout):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for key, label in (("flip_rate", "Either"), ("neg_to_pos_rate", "Normal to abnormal"),
                       ("pos_to_neg_rate", "Abnormal to normal")):
        ax.plot([r["lag"] for r in lags], [r[key] for r in lags], "o-", label=label)
    ax.set(xlabel="Lag within trigger run (queries)", ylabel="Slow decision flip rate")
    ax.legend()
    fig.savefig(output / "lag.png", dpi=160)
    plt.close(fig)
    if ranking:
        fig, axes = plt.subplots(1, 2, figsize=(9, 5), constrained_layout=True)
        for ax, name in zip(axes, ("verification", "anomaly")):
            values = np.array([r[name + "_score"] for r in ranking])
            im = ax.imshow(values.reshape(layout["layers"], layout["heads_per_layer"]), aspect="auto")
            ax.set(title=name.capitalize(), xlabel="Head", ylabel="Layer")
            fig.colorbar(im, ax=ax)
        fig.savefig(output / "heads.png", dpi=160)
        plt.close(fig)


def write_report(output, meta, lags, ranking, validation, rows, budgets):
    output.mkdir(parents=True, exist_ok=True)
    plots = not meta["options"]["no_plots"]
    if plots:
        _plot(output, lags, ranking, meta["layout"])
    for name, records in (("lags", lags), ("heads", ranking), ("validation", validation),
                          ("policies", rows), ("budgets", budgets)):
        if records:
            with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    (output / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    lines = [f"# {meta['dataset']} · Slow 再验证", "",
             "按视频拆分的预实验，不能作为全量基准结果。" if meta["pilot"] else "沿用输入日志的视频集合。",
             f"评估视频数为 {len(meta['splits']['test'])}。调用率以全部查询为分母。"
             "延迟按检出事件的视频时间计算，未计推理耗时。", ""]
    if ranking:
        for key in ("verification", "anomaly"):
            lines.append(f"- {key} 头编号为 {meta['selected_heads'][key]}")
        lines.append("")
        if plots:
            lines.extend(["![校准集各层注意力头得分](heads.png)", ""])
    if plots:
        lines.extend(["![段内 Slow 判断翻转率](lag.png)", ""])
    if budgets:
        lines.extend(["## 验证集锁定预算后的结果", "",
                      "按验证集调用率选择预算内最接近上限的配置。表中列出实际评估调用率，"
                      "随机策略取各种子均值。无可行配置的行保留在 budgets.csv。", "",
                      "| 预算 | 策略 | 参数 | 验证调用率 | 评估调用率 | Online AUC | Online AP | 短事件召回 |",
                      "|---:|---|---|---:|---:|---:|---:|---:|"])
        for r in budgets:
            if r["runs"]:
                lines.append(f"| {_percent(r['budget'])} | {r['kind']} | {r['setting']} | "
                             f"{_percent(r['validation_rate'])} | {_percent(r['slow_rate'])} | "
                             f"{_percent(r['online_auc'])} | {_percent(r['online_ap'])} | "
                             f"{_percent(r['short_recall'])} |")
        lines.append("")
    else:
        lines.extend(["未提供独立验证集。下表仅用于诊断，未选择预算参数。", ""])
    lines.extend(["## 策略明细", "",
                  "| 策略 | 调用率 | Online AUC | Online AP | 事件召回 | 平均延迟（秒） | 新增漏报 | 新增误报 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        delay = "—" if r["mean_delay_s"] is None else f"{r['mean_delay_s']:.2f}"
        lines.append(f"| {r['policy']} | {_percent(r['slow_rate'])} | {_percent(r['online_auc'])} | "
                     f"{_percent(r['online_ap'])} | {_percent(r['event_recall'])} | {delay} | "
                     f"{r['new_fn']} | {r['new_fp']} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
