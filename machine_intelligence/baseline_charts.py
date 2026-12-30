"""Dependency-free SVG figures for Phase 3 statistical baselines."""

from __future__ import annotations

from pathlib import Path

from .charts import AXIS, GRID, INK, MUTED, Svg, _machine_color, _machine_short

FONT = "Segoe UI, Arial, Helvetica, sans-serif"
METRIC_COLORS = {
    "precision": "#2563eb",
    "recall": "#0d9488",
    "f1": "#7c3aed",
    "fpr": "#dc2626",
    "event_recall": "#d97706",
}
METRIC_LABELS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "fpr": "FPR",
    "event_recall": "Event recall",
}
METHOD_SHORT = {
    "global_zscore": "Global z-score (baseline)",
    "robust_mad": "Robust median/MAD",
    "rolling_robust": "Causal rolling 30 s",
}
FAULT_SHORT = {
    "increased_vibration": "inc. vibration",
    "temperature_anomaly": "temp. anomaly",
    "increased_current": "inc. current",
    "multi_sensor_fault": "multi-sensor",
}


def _header(svg: Svg, title: str, subtitle: str) -> None:
    svg.text(28, 30, title, size=17, weight="bold")
    svg.text(28, 50, subtitle, size=11, fill=MUTED)


def _footer(svg: Svg, lines: tuple[str, ...], top: float) -> None:
    for index, line in enumerate(lines):
        svg.text(28, top + index * 16, line, size=10, fill=MUTED)


def _linear(d0: float, d1: float, r0: float, r1: float):
    if d1 == d0:
        middle = (r0 + r1) / 2.0
        return lambda _value: middle
    return lambda value: r0 + (value - d0) * (r1 - r0) / (d1 - d0)


def _fmt_metric(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _blend(light: tuple[int, int, int], dark: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    rgb = tuple(round(light[i] + (dark[i] - light[i]) * t) for i in range(3))
    return "#%02x%02x%02x" % rgb


def render_method_metrics(summary: dict[str, object]) -> str:
    """Figure 1: row-level and event-level metrics by machine and method."""
    metrics: dict[str, dict[str, dict[str, object]]] = summary["metrics"]  # type: ignore[assignment]
    machine_ids = list(metrics)
    n_rows = len(machine_ids) * (len(metrics[machine_ids[0]]) if machine_ids else 0)
    height = max(560, 178 + len(machine_ids) * 202 + 90)
    width = 1400
    title = "Phase 3 Figure 1. Statistical baseline metrics by simulated machine"
    description = (
        "Grouped bars of row-level precision, recall, F1, false-positive rate, and event recall "
        "for three statistical detection methods on each simulated machine at the 5% training alarm budget."
    )
    svg = Svg(width, height, title, description)
    _header(
        svg,
        title,
        "Primary operating point: threshold at the 95th percentile of training scores (5% training alarm budget). "
        "Bars use evaluation sessions only.",
    )
    legend_x = 28.0
    for key in ("precision", "recall", "f1", "fpr", "event_recall"):
        svg.rect(legend_x, 68, 12, 11, fill=METRIC_COLORS[key], rx=2)
        svg.text(legend_x + 17, 78, METRIC_LABELS[key], size=10)
        legend_x += 132

    left, right = 310, 1325
    plot_w = right - left
    top = 102
    x_scale = _linear(0.0, 1.0, left, right)
    footer_top = height - 46
    plot_bottom = footer_top - 48
    # The figure must fit all rows; scale row height to available vertical space.
    total_rows = max(1, n_rows + len(machine_ids))
    row_h = max(30.0, min(48.0, (plot_bottom - top) / total_rows))
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x = x_scale(tick)
        svg.line(x, top - 6, x, plot_bottom, stroke=GRID, width=1.0)
        svg.text(x, plot_bottom + 14, f"{tick:.1f}", size=8.5, fill=MUTED, anchor="middle")
    svg.text((left + right) / 2, plot_bottom + 30,
             "Metric value (0-1); FPR = row-level false-positive rate", size=10,
             fill=MUTED, anchor="middle")
    svg.line(left, plot_bottom, right, plot_bottom, stroke=AXIS, width=1.0)

    cursor = top + 8
    bar_h = max(3.5, min(8.0, (row_h - 10.0) / 6.2))
    bar_gap = 1.5
    for machine_id in machine_ids:
        machine_metrics = metrics[machine_id]
        machine_type = str(machine_metrics["global_zscore"].get("machine_type", ""))
        if not machine_type:
            # machine_type is not repeated in metrics; use the summary split for labels.
            split_machine = summary.get("split", {}).get("machines", {}).get(machine_id, {})  # type: ignore[union-attr]
            machine_type = str(split_machine.get("machine_type", "")) if isinstance(split_machine, dict) else ""
        if not machine_type:
            machine_type = "hardinge_lathe" if "LATHE" in machine_id else "shopsabre_router"
        color = _machine_color(machine_type)
        svg.rect(28, cursor - 2, 11, 11, fill=color, rx=2)
        svg.text(45, cursor + 8, f"{_machine_short(machine_type)} ({machine_id})", size=12, weight="bold")
        cursor += row_h * 0.75
        for method in ("global_zscore", "robust_mad", "rolling_robust"):
            metric = machine_metrics[method]
            events = metric["events"]  # type: ignore[assignment]
            row_y = cursor + 4
            svg.text(left - 10, row_y + 7, METHOD_SHORT[method], size=10, anchor="end")
            values = (
                ("precision", metric["precision"]),
                ("recall", metric["recall"]),
                ("f1", metric["f1_score"]),
                ("fpr", metric["false_positive_rate"]),
                ("event_recall", events["event_recall"]),  # type: ignore[index]
            )
            for index, (key, value) in enumerate(values):
                y = row_y + index * (bar_h + bar_gap)
                if value is None:
                    svg.text(left + 4, y + bar_h - 1, "n/a", size=8, fill=MUTED)
                    continue
                numeric = max(0.0, min(1.0, float(value)))
                svg.rect(
                    left, y, max(x_scale(numeric) - left, 0.4), bar_h,
                    fill=METRIC_COLORS[key], rx=1, opacity=0.9,
                    tooltip=(
                        f"{machine_id} / {method} / {METRIC_LABELS[key]}: {numeric:.4f}; "
                        f"flagged rows {metric['flagged_record_count']}, "
                        f"events {events['detected_event_count']}/{events['eval_event_count']}"  # type: ignore[index]
                    ),
                )
                svg.text(x_scale(numeric) + 4, y + bar_h - 1, _fmt_metric(numeric),
                         size=7.5, fill=INK)
            row_y += bar_h * 5 + 18
            cursor += row_h
        cursor += 12
    _footer(svg, (
        "FPR is the false-positive rate over all non-active evaluation rows. Event recall is detected events / evaluation events; an event is detected by at least one flagged sample.",
        "Models and thresholds use training sessions only; synthetic labels never enter fitting or thresholds and are used only for evaluation and a post-fitting training diagnostic. Data is simulated (seed 42).",
    ), footer_top)
    return svg.render()


def render_event_detection(summary: dict[str, object]) -> str:
    """Figure 2: per-event flagged sample share for each method."""
    per_event: list[dict[str, object]] = summary["per_event_detection"]  # type: ignore[assignment]
    width = 1400
    title = "Phase 3 Figure 2. Evaluation event detection by method and fault type"
    description = (
        "Heatmap of the share of samples flagged inside each evaluation event for three statistical "
        "detection methods on each simulated machine. Any flagged event sample counts as detection."
    )
    methods = ("global_zscore", "robust_mad", "rolling_robust")
    event_keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in per_event:
        key = (str(row["machine_id"]), str(row["event_id"]))
        if key not in seen:
            seen.add(key)
            event_keys.append(key)
    if not event_keys:
        height = 430
        svg = Svg(width, height, title, description)
        _header(svg, title, "No active evaluation events are present in this training/evaluation split.")
        svg.text(width / 2, height / 2, "No evaluation events to display", size=16,
                 fill=MUTED, anchor="middle")
        _footer(svg, (
            "The split is chronological by session per machine. Training sessions are first; evaluation sessions are last.",
            "Synthetic labels never enter fitting or thresholds; they are used only for evaluation and a post-fitting training diagnostic. Data is simulated (seed 42).",
        ), height - 46)
        return svg.render()

    machine_order: list[str] = []
    for machine_id, _event_id in event_keys:
        if machine_id not in machine_order:
            machine_order.append(machine_id)
    rows_by_key = {
        (str(row["method"]), str(row["machine_id"]), str(row["event_id"])): row
        for row in per_event
    }
    split_machines: dict[str, object] = summary.get("split", {}).get("machines", {})  # type: ignore[union-attr]
    row_h = 33
    header_h = 108
    group_header_h = 26
    group_gap = 18
    left = 352
    col_gap = 12
    col_w = (1370 - left - col_gap * (len(methods) - 1)) / len(methods)
    n_events = len(event_keys)
    height = header_h + n_events * row_h + len(machine_order) * group_header_h + (len(machine_order) - 1) * group_gap + 104
    split_machines_for_text: dict[str, object] = summary.get("split", {}).get("machines", {})  # type: ignore[union-attr]
    total_event_count = sum(
        int(info.get("train_event_count", 0)) + int(info.get("eval_event_count", 0))  # type: ignore[union-attr]
        for info in split_machines_for_text.values()
    ) if isinstance(split_machines_for_text, dict) else n_events
    eval_counts = ", ".join(
        f"{sum(1 for key in event_keys if key[0] == machine_id)} {_machine_short('hardinge_lathe' if 'LATHE' in machine_id else 'shopsabre_router').replace('Simulated ', '')}"
        for machine_id in machine_order
    )
    svg = Svg(width, height, title, description)
    _header(
        svg,
        title,
        "Each cell is the share of an event's samples flagged by a method; a dark cell means many flagged samples. "
        "Evaluation events only.",
    )
    svg.text(28, 82,
             f"Evaluation events: {n_events} of {total_event_count} distinct events across simulated machines "
             f"({eval_counts}). Cells are annotated with detected/missed status.",
             size=10, fill=MUTED)
    for col_index, method in enumerate(methods):
        col_x = left + col_index * (col_w + col_gap)
        svg.text(col_x + col_w / 2, 101, METHOD_SHORT[method], size=10, anchor="middle", weight="bold")
    cursor = header_h + 8
    for machine_id in machine_order:
        machine_events = [key for key in event_keys if key[0] == machine_id]
        machine_info = split_machines.get(machine_id, {}) if isinstance(split_machines, dict) else {}
        machine_type = str(machine_info.get("machine_type", "")) if isinstance(machine_info, dict) else ""
        if not machine_type:
            machine_type = "hardinge_lathe" if "LATHE" in machine_id else "shopsabre_router"
        color = _machine_color(machine_type)
        svg.rect(28, cursor, 11, 11, fill=color, rx=2)
        svg.text(45, cursor + 10,
                 f"{_machine_short(machine_type)} ({machine_id}) — {len(machine_events)} evaluation events",
                 size=11.5, weight="bold")
        cursor += group_header_h
        for _mid, event_id in machine_events:
            first = rows_by_key[(methods[0], machine_id, event_id)]
            fault_type = str(first["fault_type"])
            overlap_note = " *" if int(first["overlap_sample_count"]) > 0 else ""
            svg.rect(28, cursor + 8, 9, 9, fill=charts_fault_color(fault_type), rx=2)
            svg.text(
                43, cursor + 17,
                f"S{first['session_id']}  {event_id.rsplit('-', 1)[-1]}  "
                f"{FAULT_SHORT.get(fault_type, fault_type)}{overlap_note}  "
                f"({first['sample_count']} samples)",
                size=9.5,
            )
            for col_index, method in enumerate(methods):
                row = rows_by_key[(method, machine_id, event_id)]
                col_x = left + col_index * (col_w + col_gap)
                pct = float(row["flagged_event_sample_percentage"] or 0.0)
                detected = bool(row["detected"])
                if detected:
                    fill = _blend((219, 234, 254), (30, 64, 175), min(1.0, pct / 80.0))
                    text_fill = "#ffffff" if pct >= 42.0 else INK
                    label = f"detected  {pct:.1f}% of samples"
                else:
                    fill = "#f1f5f9"
                    text_fill = MUTED
                    label = "missed  (0%)"
                tooltip = (
                    f"{method} / {event_id} ({fault_type}): detected={detected}, "
                    f"flagged samples {row['flagged_event_samples']}/{row['sample_count']} "
                    f"({pct:.1f}%), latency {row['detection_latency_seconds']} s"
                )
                svg.rect(col_x, cursor + 3, col_w, 25, fill=fill, rx=3, tooltip=tooltip)
                svg.text(col_x + col_w / 2, cursor + 19, label, size=9.5,
                         fill=text_fill, anchor="middle", weight="bold" if detected else "normal")
            cursor += row_h
        cursor += group_gap
    footer_top = height - 48
    svg.text(28, cursor + 6,
             "* marks events with overlap rows (active_event_count = 2); all their flagged samples count for the event.",
             size=9.5, fill=MUTED)
    _footer(svg, (
        "Cell shading is the share of event samples flagged; any flagged sample counts as event detection. Latency and per-event counts are in per_event_detection.csv.",
        "Synthetic labels never enter fitting or thresholds; used only for evaluation and a post-fitting training diagnostic. Annotations are not confirmed physical faults. Data is simulated (seed 42).",
    ), footer_top)
    return svg.render()


def charts_fault_color(fault_type: str) -> str:
    return {
        "increased_vibration": "#e11d48",
        "temperature_anomaly": "#ea580c",
        "increased_current": "#7c3aed",
        "multi_sensor_fault": "#0f766e",
    }.get(fault_type, "#64748b")


BASELINE_FIGURES: tuple[tuple[str, object], ...] = (
    ("phase3_method_metrics.svg", render_method_metrics),
    ("phase3_event_detection.svg", render_event_detection),
)


def write_baseline_figures(summary: dict[str, object], figures_dir: str | Path) -> list[Path]:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, renderer in BASELINE_FIGURES:
        path = figures_dir / filename
        path.write_text(renderer(summary), encoding="utf-8", newline="\n")  # type: ignore[operator]
        written.append(path)
    return written
